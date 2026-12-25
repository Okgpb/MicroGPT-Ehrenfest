"""Local reproduction bundle containing only the selected checkpoints."""
import argparse
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json
from .probe import HERE,OUT,select,require


def check_prior():
    old=HERE.parent/"markov_property"
    if not old.exists():
        return
    expected=json.loads((HERE/"prior_sha256.json").read_text())
    actual={f.relative_to(HERE.parent).as_posix():sha256(f.read_bytes()).hexdigest()
            for f in old.rglob("*") if f.is_file()}
    require(actual==expected,"Prior directory differs from initial baseline")
    print("Prior files verified",len(actual))


def build(archive):
    check_prior()
    rows,weights=select(archive)
    dest=HERE/"Task2-formal-60.zip"
    base=HERE.parent
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for filename in ("core/__init__.py","core/common.py","core/model.py","core/diagnostics.py",
                         "core/random_walk.py","core/training.py","phase2b/__init__.py","phase2b/protocol.py"):
            z.write(base/filename,filename)
        for folder in (HERE,HERE/"figures",OUT):
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.suffix!=".zip":
                    z.write(f,f.relative_to(base))
        for k,row in rows.items():
            z.writestr(f"{HERE.name}/inputs/"+Path(row["checkpoint_file"]).name,weights[k])
    with ZipFile(dest) as z:
        require(z.testzip() is None and sum(f.endswith(".pt") for f in z.namelist())==60,"Bad ZIP")
    print(dest,dest.stat().st_size,sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--archive",type=Path)
    build(cli.parse_args().archive)
