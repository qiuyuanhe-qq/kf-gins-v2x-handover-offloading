# Ubuntu 22.04 notes

For the paper figures, only the Python workflow is required:

```bash
python3 -m venv python_proxy/.venv
source python_proxy/.venv/bin/activate
pip install -r python_proxy/requirements.txt
bash scripts/smoke_test.sh
```

The optional OMNeT++ CSV-controller bridge was tested with the following local toolchain:

- OMNeT++ 6.1.x
- INET 4.5.x
- Veins 5.3.x
- SUMO 1.22.x
- Simu5G 1.2.x, only for optional CSV logging

The bridge is not the statistical source of the paper figures.
