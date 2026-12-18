"""Build TID 1500 Imaging Measurement Report SRs from ImageFindings, with highdicom.

Pure functions, no Holoscan, so they can be tested on any host.

Each SR:
  - copies Patient and Study identity from its source image (highdicom `evidence=`),
    so it lands in the source study rather than as an orphan;
  - lists the source in CurrentRequestedProcedureEvidenceSequence and in the Image
    Library, and names it as the Source Image of the measurement group;
  - identifies the algorithm (name, version) per TID 4019 and the observer device;
  - carries the coded evaluations and numeric measurements.

Stable identity: SOP Instance and Tracking UIDs derive from the ordered source SOP
UIDs, algorithm and version. Series UID derives from study, algorithm and version.
The canonical source date/time policy is retained. Rounding reduces but cannot
guarantee byte-for-byte equality across GPU/batch configurations.
"""

from typing import Iterable, List, Union

import highdicom as hd
from pydicom.sr.codedict import codes
from pydicom.sr.coding import Code
from pydicom.uid import generate_uid
from highdicom.sr.value_types import (ContainerContentItem, ContentSequence, ImageContentItem, CodeContentItem, NumContentItem, UIDRefContentItem)

from map_ops.image_finding import ImageFinding, MultiImageFinding

# No verified standard code for "AI analysis of an ophthalmic photograph" is available in
# pydicom's dictionary, so the procedure defaults to a private-scheme code. Override per MAP.
DEFAULT_PROCEDURE = Code("AI-IMAGE-ANALYSIS", "99QTIM", "AI image analysis")

# Root for the UIDs we mint: pydicom's public root, as earlier SRs used. Never change it
# casually: every UID would change.
UID_ROOT = "1.2.826.0.1.3680043.8.498."


def stable_uid(*parts: str) -> str:
    """Same parts -> same UID, always (SHA-512 of the parts under UID_ROOT)."""
    return generate_uid(prefix=UID_ROOT, entropy_srcs=["map_ops-sr", *map(str, parts)])


def algorithm_device_uid(algorithm_name: str, algorithm_version: str) -> str:
    """A stable UID for the algorithm as an observer device.

    Deterministic, so every SR from the same model version names the same device. That
    makes "which results did version X produce" a plain tag query.
    """
    return generate_uid(entropy_srcs=["map_ops-algorithm", algorithm_name, algorithm_version])


def _remove_volatile(sr: hd.sr.ComprehensiveSR, source) -> None:
    """Replace what highdicom fills from the clock with values tied to the source image."""
    sr.ContentDate = source.get("ContentDate") or source.get("StudyDate") or "19000101"
    sr.ContentTime = source.get("ContentTime") or source.get("StudyTime") or "000000"
    for keyword in ("InstanceCreationDate", "InstanceCreationTime", "SeriesDate", "SeriesTime"):
        if keyword in sr:
            delattr(sr, keyword)
    for item in sr.get("ContributingEquipmentSequence", []):
        if "ContributionDateTime" in item:
            del item.ContributionDateTime


# highdicom 0.28.2's automatic ImageLibrary does not map OCT en face SOP Class
# 1.2.840.10008.5.1.4.1.1.77.1.5.7 to a coded modality. Construct TID 1600
# with public SR content-item classes, using the real CID 29 DCM OPTENF code.
# No monkeypatch, no substitution of the real source SOP Class/Instance UIDs.
EN_FACE_SOP = "1.2.840.10008.5.1.4.1.1.77.1.5.7"


def _en_face_library(sources):
    library = ContainerContentItem(name=codes.DCM.ImageLibrary, relationship_type="CONTAINS")
    groups = []
    for ds in sources:
        group = ContainerContentItem(name=codes.DCM.ImageLibraryGroup, relationship_type="CONTAINS")
        item = ImageContentItem(name=Code("260753009", "SCT", "Source"),
            referenced_sop_class_uid=ds.SOPClassUID,
            referenced_sop_instance_uid=ds.SOPInstanceUID, relationship_type="CONTAINS")
        descriptors = [CodeContentItem(name=codes.DCM.Modality,
            value=Code("OPTENF", "DCM", "Ophthalmic Tomography En Face"),
            relationship_type="HAS ACQ CONTEXT")]
        if ds.get("FrameOfReferenceUID"):
            descriptors.append(UIDRefContentItem(name=codes.DCM.FrameOfReferenceUID,
                value=ds.FrameOfReferenceUID, relationship_type="HAS ACQ CONTEXT"))
        for name, value in ((codes.DCM.PixelDataRows, ds.Rows), (codes.DCM.PixelDataColumns, ds.Columns)):
            descriptors.append(NumContentItem(name=name, value=int(value),
                unit=Code("{pixels}", "UCUM", "Pixels"), relationship_type="HAS ACQ CONTEXT"))
        item.ContentSequence = ContentSequence(descriptors)
        group.ContentSequence = ContentSequence([item])
        groups.append(group)
    library.ContentSequence = ContentSequence(groups)
    return library


def build_sr(
    finding: Union[ImageFinding, MultiImageFinding],
    *,
    algorithm_name: str,
    algorithm_version: str,
    manufacturer: str,
    series_description: str,
    procedure_reported: Code = DEFAULT_PROCEDURE,
    series_number: int = 9000,
) -> hd.sr.ComprehensiveSR:
    """One SR for a single source or an ordered combination of sources."""
    sources = finding.sources if isinstance(finding, MultiImageFinding) else [finding.source]
    source = sources[0]
    source_uids = tuple(str(s.SOPInstanceUID) for s in sources)
    key = (algorithm_name, algorithm_version)

    algorithm = hd.sr.AlgorithmIdentification(name=algorithm_name, version=algorithm_version)
    observer = hd.sr.ObservationContext(
        observer_device_context=hd.sr.ObserverContext(
            observer_type=codes.DCM.Device,
            observer_identifying_attributes=hd.sr.DeviceObserverIdentifyingAttributes(
                uid=algorithm_device_uid(*key),
                name=algorithm_name,
                manufacturer_name=manufacturer,
                model_name=f"{algorithm_name} {algorithm_version}",
            ),
        )
    )

    group = hd.sr.MeasurementsAndQualitativeEvaluations(
        tracking_identifier=hd.sr.TrackingIdentifier(
            uid=stable_uid("tracking", *source_uids, *key), identifier=algorithm_name
        ),
        algorithm_id=algorithm,
        qualitative_evaluations=[hd.sr.QualitativeEvaluation(e.name, e.value) for e in finding.evaluations] or None,
        measurements=[
            hd.sr.Measurement(name=m.name, value=m.value, unit=m.unit, algorithm_id=algorithm)
            for m in finding.measurements
        ]
        or None,
        source_images=[
            hd.sr.SourceImageForMeasurementGroup(
                referenced_sop_class_uid=s.SOPClassUID,
                referenced_sop_instance_uid=s.SOPInstanceUID,
            ) for s in sources
        ],
    )

    manual_library = all(str(ds.SOPClassUID) == EN_FACE_SOP for ds in sources)
    report = hd.sr.MeasurementReport(
        observation_context=observer,
        procedure_reported=procedure_reported,
        imaging_measurements=[group],
        referenced_images=None if manual_library else sources,
    )

    if manual_library:
        root = report[0]
        items = list(root.ContentSequence)
        i = next(i for i, item in enumerate(items) if item.name == codes.DCM.ImagingMeasurements)
        items.insert(i, _en_face_library(sources))
        root.ContentSequence = ContentSequence(items)

    sr = hd.sr.ComprehensiveSR(
        evidence=sources,
        content=report,
        series_instance_uid=stable_uid("series", source.StudyInstanceUID, *key),
        series_number=series_number,
        sop_instance_uid=stable_uid("sr", *source_uids, *key),
        instance_number=int(source.get("InstanceNumber") or 1),
        manufacturer=manufacturer,
        manufacturer_model_name=algorithm_name,
        software_versions=algorithm_version,
        series_description=series_description,
        is_complete=True,
        is_final=False,
        is_verified=False,
    )
    if hasattr(source, "IssuerOfPatientID"):
        sr.IssuerOfPatientID = source.IssuerOfPatientID
    if hasattr(source, "IssuerOfPatientIDQualifiersSequence"):
        sr.IssuerOfPatientIDQualifiersSequence = source.IssuerOfPatientIDQualifiersSequence
    _remove_volatile(sr, source)
    return sr


def build_srs(findings: Iterable[Union[ImageFinding, MultiImageFinding]], **kwargs) -> List[hd.sr.ComprehensiveSR]:
    """SRs for a batch: one per finding. kwargs are build_sr's."""
    return [build_sr(finding, **kwargs) for finding in findings]
