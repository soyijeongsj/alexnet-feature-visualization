# AlexNet Feature Visualization

This project looks at what different channels in a pretrained AlexNet respond
to. You can upload an image, view its activation map, and compare it with
generated patterns and examples from Imagenette. The model is not retrained.

## Setup

Uses Python and uv. The required packages are installed with:

```bash
uv add numpy torch torchvision pillow pandas matplotlib streamlit
```

## How to run

Run these commands from the project folder.

To generate the dataset results:

```bash
uv run python experiment.py
```

To open the app:

```bash
uv run python -m streamlit run app.py
```

The first run downloads the dataset and pretrained weights. Results are saved
in `results/`. For another experiment, change `results_folder` in
`experiment.py` to a new folder and select that folder in the app.
Dataset examples are only available for channels included in the experiment.

## Files

- `model.py`: loads AlexNet, gets activation maps, and optimizes image pixels.
- `experiment.py`: runs the experiment and saves images, scores, and plots.
- `app.py`: the Streamlit demo.
