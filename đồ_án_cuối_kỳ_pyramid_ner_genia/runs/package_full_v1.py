"""Build one versioned source ZIP and 31 run-specific Kaggle notebooks.

No training, Kaggle upload, TEST scoring, or pretrained-weight download.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

from runs.full_matrix import BIO_SHA256, contextual_command, validate_rows


ROOT = Path(__file__).resolve().parents[1]
OLD_WHEEL_ZIP = ROOT.parent / "Pyramid_Kaggle_Pilot_V1_Upload" / "source" / "pyramid_genia_pilot_v1.zip"
WHEELS = ("blessed-1.52.0-py3-none-any.whl", "gpustat-1.1.1-py3-none-any.whl",
          "jinxed-2.1.0-py2.py3-none-any.whl", "nvidia_ml_py-13.615.71-py3-none-any.whl")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_files():
    paths = [Path("train_ner.py")]
    for directory in ("data", "functions", "layers", "layers/encodings",
                      "models", "utils", "baselines/ju2018"):
        paths.extend(sorted(path.relative_to(ROOT)
                            for path in (ROOT / directory).glob("*.py")))
    paths += [Path("runs") / name for name in
              ("checkpointing.py", "network_debug.py", "wandb_auth.py", "wandb_tracking.py", "full_matrix.py",
               "cpu_preflight_v1.py",
               "measure_throughput_v1.py", "validate_contextual_v1.py",
               "gen_bert_emb.py", "gen_albert_emb.py",
               "gen_bert_flair_emb.py", "gen_albert_flair_emb.py",
               "gen_albert_bert_emb.py")]
    paths += sorted(path.relative_to(ROOT) for path in
                    (ROOT / "datasets/protocol_clean_v1").glob("*"))
    return [path for path in paths if (ROOT / path).is_file()]


def notebook(run_id, package_name):
    setup = """from pathlib import Path
import hashlib, json, os, sys, zipfile, subprocess, shutil
INPUT = Path(os.environ.get('FULL_V1_INPUT_ROOT', '/kaggle/input'))
WORK = Path(os.environ.get('FULL_V1_WORK_ROOT', '/kaggle/working'))
RUN_ID = __RUN_ID__
PACKAGE_NAME = __PACKAGE_NAME__
matches = list(INPUT.rglob(PACKAGE_NAME))
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
if len(matches) == 1:
    archive = matches[0]
    sidecar = archive.with_suffix(archive.suffix + '.sha256')
    assert sidecar.is_file() and sha(archive) == sidecar.read_text().split()[0]
    source = WORK / 'pyramid_full_v1'
    assert not source.exists(), 'Fresh working directory required'
    with zipfile.ZipFile(archive) as z:
        z.extractall(WORK)
else:
    extracted = list(INPUT.rglob('pyramid_full_v1/package_manifest.json'))
    assert len(extracted) == 1, f'Expected one extracted package: {extracted}'
    source = extracted[0].parent
manifest = json.loads((source / 'package_manifest.json').read_text(encoding='utf-8'))
for name, expected in manifest['files'].items():
    assert sha(source / name) == expected, name
run = json.loads((source / 'run_manifests' / (RUN_ID + '.json')).read_text(encoding='utf-8'))
assert run['protocol'] == 'protocol_clean_v1'
assert run['status'] == 'PENDING', 'Completed seed-42 run is protected'
sys.path.insert(0, str(source))
vendor = WORK / 'vendor'
if not vendor.exists():
    import psutil, wcwidth, six, tqdm, transformers, torch
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index',
                    '--no-deps', '--find-links', str(source / 'wheels'),
                    '--target', str(vendor),
                    'gpustat==1.1.1', 'blessed==1.52.0',
                    'jinxed==2.1.0', 'nvidia-ml-py==13.615.71'], check=True)
sys.path[:0] = [str(vendor), str(source)]
os.environ['PYTHONPATH'] = os.pathsep.join(
    [str(vendor), str(source), os.environ.get('PYTHONPATH', '')])
import gpustat
override_bio = os.environ.get('FULL_V1_BIO_PATH')
bio_matches = ([Path(override_bio)] if override_bio
               else list(INPUT.rglob('bio_embedding_extrinsic')))
assert len(bio_matches) == 1, f'Expected one BioWordVec binary: {bio_matches}'
bio = bio_matches[0]
assert sha(bio) == run['biowordvec_sha256']
for split in ('train', 'valid', 'test'):
    name = f'datasets/protocol_clean_v1/{split}.GENIA.json'
    assert sha(source / name) == run['dataset_sha256'][split]
context = None
if run['contextual_file']:
    contextual_matches = list(INPUT.rglob(Path(run['contextual_file']).name))
    assert len(contextual_matches) == 1, f'Expected one contextual input: {contextual_matches}'
    context = contextual_matches[0]
    from runs.validate_contextual_v1 import validate
    evidence = validate(run['id'], context, source / 'datasets/protocol_clean_v1')
    assert evidence['embedding_sha256'] == sha(context)
print('SOURCE/V1/BioWordVec/contextual integrity PASS; no training or TEST scoring')
"""
    preflight = """preflight_cmd = [sys.executable, '-m', 'runs.cpu_preflight_v1',
                 '--run', RUN_ID, '--source', str(source), '--bio', str(bio)]
if context is not None:
    preflight_cmd += ['--contextual', str(context)]
subprocess.run(preflight_cmd, cwd=source, check=True)
print('CPU mini-batch and checkpoint preflight PASS; no training epoch or TEST scoring')
"""
    execute = """from kaggle_secrets import UserSecretsClient
if not os.environ.get('WANDB_API_KEY'):
    wandb_key = UserSecretsClient().get_secret('Wandb')
    assert wandb_key, 'Kaggle Secret Wandb is empty'
    os.environ['WANDB_API_KEY'] = wandb_key
os.environ['WANDB_PROJECT'] = 'Pyramid'
os.environ['EXPERIMENT_ID'] = RUN_ID
from runs.full_matrix import command
run_output = WORK / run['output_dir']
RESUME_INPUT = None  # Optional attached output from a previously completed Kaggle version.
if RESUME_INPUT is not None:
    resume_source = Path(RESUME_INPUT)
    assert resume_source.is_dir() and not run_output.exists()
    shutil.copytree(resume_source, run_output)
else:
    assert not run_output.exists(), 'Refusing to overwrite an existing run'
cmd = command(run, sys.executable, source, bio, WORK / 'runs/results',
              contextual_path=context, device='cuda:0')
if RESUME_INPUT is not None:
    last = run_output / ('last_resume.pt' if run['id'] == 'B0'
                         else 'best_valid.last_resume.pt')
    assert last.is_file(), 'Missing epoch-boundary resume checkpoint'
    cmd += (['--resume-from', str(last)] if run['id'] == 'B0'
            else ['--resume_from', str(last)])
assert '--final_eval_only' not in cmd and '--final-eval-only' not in cmd
assert run_output == WORK / run['output_dir']
run_output.mkdir(parents=True, exist_ok=True)
(run_output / 'run_manifest.json').write_text(json.dumps(run, indent=2) + '\\n',
                                               encoding='utf-8')
subprocess.run(cmd, cwd=source, check=True)
checkpoint = (run_output / 'best_valid.pt' if run['id'] == 'B0'
              else run_output / 'best_valid.pt')
assert checkpoint.is_file(), 'Best VALID checkpoint missing'
if run['id'] in ('R0', 'O1', 'O2', 'O3'):
    throughput = run_output / 'valid_throughput.json'
    subprocess.run([sys.executable, 'runs/measure_throughput_v1.py',
                    '--checkpoint', str(run_output / 'best_valid'),
                    '--data-dir', str(source / 'datasets/protocol_clean_v1'),
                    '--device', 'cuda:0', '--output', str(throughput)],
                   cwd=source, check=True)
print('RUN COMPLETE, best VALID checkpoint:', checkpoint)
"""
    setup = setup.replace("__RUN_ID__", repr(run_id)).replace("__PACKAGE_NAME__", repr(package_name))
    cells = [{"cell_type": "markdown", "metadata": {},
              "source": [f"# GENIA V1 full run {run_id}\\n",
                         "Attach the new source ZIP, the existing BioWordVec dataset, "
                         "and the validated contextual pickle for H runs. "
                         "The first code cell verifies inputs; the second performs a CPU "
                         "mini-batch/checkpoint preflight; the third reads Kaggle Secret "
                         "Wandb and trains once when run in the Editor with Internet on. "
                         "TEST is never evaluated.\\n"]},
             {"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": setup.splitlines(keepends=True)},
             {"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": preflight.splitlines(keepends=True)},
             {"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": execute.splitlines(keepends=True)}]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
              "language": "python", "name": "python3"},
              "kaggle": {"accelerator": "gpu", "internet": True}},
            "nbformat": 4, "nbformat_minor": 5}


def build(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_bytes = {str(path).replace("\\", "/"): (ROOT / path).read_bytes()
                  for path in source_files()}
    expected_data = json.loads(
        (ROOT / "datasets/protocol_clean_v1/build_manifest.json").read_text(encoding="utf-8"))
    for name, expected in expected_data["outputs"].items():
        if digest(file_bytes[name]) != expected:
            raise ValueError(f"Locked data changed: {name}")
    with zipfile.ZipFile(OLD_WHEEL_ZIP) as old:
        for name in WHEELS:
            matches = [x for x in old.namelist() if x.endswith("/wheels/" + name)]
            if len(matches) != 1:
                raise ValueError(f"Missing offline wheel {name}")
            file_bytes["wheels/" + name] = old.read(matches[0])
    source_hashes = {name: digest(content) for name, content in sorted(file_bytes.items())}
    fingerprint = digest("".join(f"{name} {value}\n" for name, value in
                                 source_hashes.items()).encode("utf-8"))
    builder_hash = digest(Path(__file__).read_bytes())
    package_id = "pyramid_full_v1_" + digest((fingerprint + builder_hash).encode())[:12]
    rows = validate_rows()
    dataset_hashes = {split: source_hashes[f"datasets/protocol_clean_v1/{split}.GENIA.json"]
                      for split in ("train", "valid", "test")}
    for row in rows:
        run = {**row, "package_id": package_id,
               "source_fingerprint_sha256": fingerprint,
               "biowordvec_sha256": BIO_SHA256, "dataset_sha256": dataset_hashes}
        if row["lm_components"]:
            run["contextual_preparation_command"] = contextual_command(
                row, "python", ".", row["contextual_file"])
        name = f"run_manifests/{row['id']}_seed{row['seed']}.json"
        file_bytes[name] = (json.dumps(run, indent=2) + "\n").encode("utf-8")
    manifest = {"package_id": package_id,
                "upstream_commit": "d94ed0e63a6eb2fb79118834a0911628ddda38a3",
                "source_fingerprint_sha256": fingerprint,
                "builder_sha256": builder_hash,
                "files": {name: digest(content) for name, content in sorted(file_bytes.items())},
                "bio_input_external_sha256": BIO_SHA256,
                "contextual_inputs_external": True, "runs": 31,
                "local_builder_python": sys.version.split()[0],
                "runtime_modules_required": ["torch", "numpy", "transformers",
                                             "tqdm", "six", "psutil", "wcwidth"],
                "offline_wheels": list(WHEELS),
                "no_training_performed": True}
    file_bytes["package_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    zip_path = output_dir / (package_id + ".zip")
    if zip_path.exists():
        raise FileExistsError(f"Package already exists: {zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        for name, content in sorted(file_bytes.items()):
            info = zipfile.ZipInfo("pyramid_full_v1/" + name, (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    zip_hash = digest(zip_path.read_bytes())
    zip_path.with_suffix(".zip.sha256").write_text(
        f"{zip_hash}  {zip_path.name}\n", encoding="utf-8")
    notebook_dir = output_dir / "notebooks"
    notebook_dir.mkdir(exist_ok=True)
    for row in rows:
        run_id = f"{row['id']}_seed{row['seed']}"
        (notebook_dir / f"{run_id}.ipynb").write_text(
            json.dumps(notebook(run_id, zip_path.name), indent=1) + "\n",
            encoding="utf-8")
    return {"package": str(zip_path), "sha256": zip_hash,
            "package_id": package_id, "notebooks": len(rows),
            "source_files": len(source_hashes), "zip_entries": len(file_bytes)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT.parent / "Pyramid_Full_V1_Package")
    args = parser.parse_args()
    print(json.dumps(build(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
