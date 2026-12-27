"""Generate three missing views from one upright photograph.

Run modules from radiance-fields-experiments with the project environment.

    python -m precision.atlas.views.reproduce --atlas  # print the full training sequence
    python -m precision.atlas.views.predict photo.jpg output
    python -m precision.atlas.views.predict photo.jpg output --latent-only

After selecting the verified branch, start the local viewer and check its output
from another shell with python -m precision.atlas.views.live and again with
--replication. These checks use the loopback service on port 8765.

The direct code experiment uses a distinct image codec. The selected joint
model consumes both projected view features and color residuals. Atlas-64,
the previous Atlas-128 and Stage 19 are evaluated with their original weights.
"""

from .. import SEED, WORK

ROOT = WORK / "views"
ROOT.mkdir(exist_ok=True)
