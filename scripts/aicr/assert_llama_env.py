"""Hard guard against mixing the Llama and GPT-2 pipelines (called by aicr_env.sh, i.e. by EVERY Llama job on AICR and Explorer).

On Explorer the shared conda env has an editable install of ``specdec_af`` that points at the GPT-2 repo
(~/sdaf-gpt2); the Llama jobs only get the right code because aicr_env.sh puts $SDAF_REPO first on PYTHONPATH. This check makes
that explicit: it fails the job at startup unless (1) ``specdec_af`` is imported from $SDAF_REPO and (2) the model family is
llama32_1b (SPECDEC_FAMILY set and honoured). Checkpoints carry a ``family`` field that the loaders also verify.
"""
import os
import sys

repo = os.path.realpath(os.environ["SDAF_REPO"])
import specdec_af  # noqa: E402
from specdec_af.models.family import SPEC  # noqa: E402

f = os.path.realpath(specdec_af.__file__)
bad = []
if not f.startswith(repo + os.sep):
    bad.append(f"specdec_af imported from {f}, expected under {repo} (editable install of another repo shadowing PYTHONPATH?)")
if os.environ.get("SPECDEC_FAMILY") != "llama32_1b" or SPEC.name != "llama32_1b":
    bad.append(f"family: SPECDEC_FAMILY={os.environ.get('SPECDEC_FAMILY')!r}, SPEC.name={SPEC.name!r}; expected llama32_1b")
if bad:
    print("FATAL: Llama/GPT-2 mix-up guard:\n  " + "\n  ".join(bad), file=sys.stderr)
    sys.exit(1)
print(f"llama guard OK: specdec_af from {f}  family={SPEC.name}")
