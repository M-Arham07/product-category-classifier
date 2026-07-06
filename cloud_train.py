
import modal

app = modal.App("product-category-training")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir(".", remote_path="/root/project")
    .env({
        "RUNNING_ON_MODAL": "1",
        "SAVE_DIR": "/runs",
    })
)

volume = modal.Volume.from_name("training-runs", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",
    timeout=60 * 60 * 3,
    volumes={"/runs": volume},
)
def run_training():
    import os
    import sys
    import subprocess

    os.chdir("/root/project")

    subprocess.run(
        ["python", "train.py"],
        stdout=sys.stdout,
        stderr=sys.stderr,
        check=True,
    )

    volume.commit()


@app.local_entrypoint()
def main():
    run_training.remote() 

