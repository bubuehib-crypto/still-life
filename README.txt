Still Life - local AI image reconstruction (Windows)

GET THE EXE (built free in the cloud by GitHub):
1. Make a free account at github.com and create a new repository.
2. On the repo page choose "uploading an existing file" and drag in the
   CONTENTS of this folder (app.py, requirements.txt, .github, README.txt).
   Commit the upload.
3. Open the Actions tab. The "Build Windows exe" run starts by itself
   (or press Run workflow). It takes 15-30 minutes.
4. When it turns green, open it and download the StillLife-windows artifact.
5. Unzip it and double-click StillLife.exe. Keep the whole folder together.

First Generate downloads the SD-Turbo model (~2 GB), then it works offline.
NVIDIA GPU recommended. The folder is several GB because it bundles PyTorch.
