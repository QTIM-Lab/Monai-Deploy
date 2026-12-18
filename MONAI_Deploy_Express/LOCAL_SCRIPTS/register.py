#!/usr/bin/env python3
"""Register our workflows and per-MAP AEs with the running stack. Safe to re-run.

    python3 LOCAL_SCRIPTS/register.py

1. Every workflows/*.json is created, or updated in place if a workflow with that name exists
   (skipped when unchanged, so re-runs don't pile up revisions).
2. Every per-MAP AE in MAP_AES is (re)created on the Informatics Gateway with `workflows` set to that
   MAP's workflow id, so a study sent to that AE runs that one workflow and nothing else. Grouping and
   ignored SOP classes are copied from the MONAI-DEPLOY AE (configs/config-ig.sh is their source).
   Each AE also needs a matching DicomModalities entry in configs/orthanc.json.

3. The IG export destination ORTHANC (where every workflow sends results) is pointed at PACS_DICOM from
   .env (Docker host name:port, AE ORTHANC; LOCAL_SCRIPTS/pacs.py) and C-ECHOed. This is the PACS switch.

Workflow ids change when MongoDB is wiped, which is why the AEs are made here and not in config-ig.sh.

GPU per model (host setting, not in the committed workflow files): each workflow's MAP task gets
env_CUDA_VISIBLE_DEVICES from GPU_<WORKFLOW NAME> in .env (or the environment), e.g. GPU_FUNDUS_VESSELS=1;
unset = 0. The Task Manager passes env_* into the MAP container, so that model's MAPs see only that GPU.
"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pacs

IG = "http://127.0.0.1:5000"
WM = "http://127.0.0.1:5001"
WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"


def gpu_for(workflow_name):
    """GPU_<NAME> (e.g. GPU_FUNDUS_VESSELS) from the environment or .env; default "0"."""
    return pacs.env("GPU_" + workflow_name.upper().replace("-", "_"), "0")


def with_gpu(wf):
    """The workflow with env_CUDA_VISIBLE_DEVICES set on its docker (MAP) tasks. Always explicit, so a
    changed or removed .env setting also updates a workflow registered earlier."""
    gpu = gpu_for(wf["name"])
    for task in wf["tasks"]:
        if task.get("type") == "docker":
            task.setdefault("args", {})["env_CUDA_VISIBLE_DEVICES"] = gpu
    return wf, gpu

# AE title (max 16 characters) -> workflow name
MAP_AES = {"LATERALITY": "aireadi-laterality", "VESSELS": "fundus-vessels", "DISC-FOVEA": "disc-detection",
           "ABNORMAL-OD": "abnormal-cfp-od",
           "OCTA-INNER": "abnormal-octa-inner"}


def call(method, url, body=None, ok=(200, 201)):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode()
            return resp.status, (json.loads(text) if text else None)
    except urllib.error.HTTPError as exc:
        if exc.code in ok:
            return exc.code, None
        return exc.code, exc.read().decode()[:300]


def wait_for_services(timeout=180):
    """Until the WM answers and configure-ig has created the MONAI-DEPLOY AE (a few seconds after start)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if call("GET", f"{WM}/workflows?pageSize=1")[0] == 200 and call("GET", f"{IG}/config/ae/MONAI-DEPLOY")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(3)
    sys.exit("Workflow Manager / MONAI-DEPLOY AE not ready; is the stack up? (docker compose ps)")


def same(stored, ours):
    """True if `stored` holds everything in `ours`. The WM adds defaults and changes key case on save."""
    if isinstance(ours, dict):
        if not isinstance(stored, dict):
            return False
        stored = {k.lower(): v for k, v in stored.items()}
        return all(k.lower() in stored and same(stored[k.lower()], v) for k, v in ours.items())
    if isinstance(ours, list):
        return isinstance(stored, list) and len(stored) == len(ours) and all(map(same, stored, ours))
    return stored == ours


def register_workflows():
    _, listing = call("GET", f"{WM}/workflows?pageSize=1000")
    existing = {w["workflow"]["name"]: w for w in listing["data"]}
    ids = {}
    for path in sorted(WORKFLOWS.glob("*.json")):
        wf, gpu = with_gpu(json.loads(path.read_text()))
        name = wf["name"]
        if name in existing:
            current = existing[name]
            ids[name] = current["workflow_id"]
            if same(current["workflow"], wf):
                print(f"workflow {name} {wf['version']}: unchanged (GPU {gpu})")
                continue
            status, resp = call("PUT", f"{WM}/workflows/{current['workflow_id']}",
                                {"original_workflow_name": name, "workflow": wf})
            print(f"workflow {name} {wf['version']}: updated ({status}), GPU {gpu}")
        else:
            status, resp = call("POST", f"{WM}/workflows", wf)
            if status not in (200, 201):
                sys.exit(f"workflow {name}: register failed ({status}): {resp}")
            ids[name] = resp["workflow_id"]
            print(f"workflow {name} {wf['version']}: created, GPU {gpu}")
    return ids


def register_map_aes(ids):
    status, template = call("GET", f"{IG}/config/ae/MONAI-DEPLOY")
    if status != 200:
        sys.exit("MONAI-DEPLOY AE missing; configure-ig should create it at stack start")
    for ae, workflow in MAP_AES.items():
        if workflow not in ids:
            sys.exit(f"AE {ae}: workflow {workflow!r} not found in workflows/")
        call("DELETE", f"{IG}/config/ae/{ae}", ok=(200, 404))
        body = {
            "name": ae,
            "aeTitle": ae,
            "workflows": [ids[workflow]],
            "grouping": template["grouping"],
            "timeout": template["timeout"],
            "ignoredSopClasses": template["ignoredSopClasses"],
        }
        status, resp = call("POST", f"{IG}/config/ae", body)
        if status not in (200, 201):
            sys.exit(f"AE {ae}: create failed ({status}): {resp}")
        print(f"AE {ae} -> {workflow} ({ids[workflow][:8]}), grouping {template['grouping']}")


def register_destination():
    host, _, port = pacs.DICOM.rpartition(":")
    want = {"name": "ORTHANC", "aeTitle": "ORTHANC", "hostIp": host, "port": int(port)}
    status, current = call("GET", f"{IG}/config/destination/ORTHANC", ok=(200, 404))
    if status == 200 and current and all(current.get(k) == v for k, v in want.items()):
        print(f"destination ORTHANC: unchanged ({pacs.DICOM})")
    else:
        call("DELETE", f"{IG}/config/destination/ORTHANC", ok=(200, 404))
        status, resp = call("POST", f"{IG}/config/destination", want)
        if status not in (200, 201):
            sys.exit(f"destination ORTHANC -> {pacs.DICOM}: create failed ({status}): {resp}")
        print(f"destination ORTHANC -> {pacs.DICOM}")
    status, resp = call("GET", f"{IG}/config/destination/cecho/ORTHANC")
    print(f"destination ORTHANC C-ECHO: {'ok' if status == 200 else f'FAILED ({status}) {resp}'}")


if __name__ == "__main__":
    wait_for_services()
    register_destination()
    register_map_aes(register_workflows())
