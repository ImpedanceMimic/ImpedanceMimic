#!/usr/bin/env python
"""Run rl/validation/validate.py on an embodiment variant (see emb_runtime.activate). `--body` selects the variant,
and every other argument is passed to validate.py:

    python embodiments/validate_embodiment.py --body g1 --run <run directory> --no-html --no-video
    python embodiments/validate_embodiment.py --body g1 --run <run directory> --subject G1/Moore2015_subject10
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emb_runtime

if __name__ == '__main__':
    body, rest = emb_runtime.pop_body(sys.argv[1:])
    meta, validate = emb_runtime.activate(body)
    sys.argv = [validate.__file__] + rest
    validate.main()
