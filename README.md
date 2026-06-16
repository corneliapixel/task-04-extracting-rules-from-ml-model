# Rule-Extraction Playground

An interactive dashboard demonstrating three key methods for extracting human-readable IF-THEN rules from a trained "black box" machine learning classifier:

1. **Global Decision-Tree Surrogate**: Mimics the opaque model globally by training a shallow decision tree surrogate, allowing rules to be read directly off path decisions.
2. **Greedy Decision Set (Sequential Covering)**: Mines a set of high-precision conjunctive rules from the data to capture logic patterns globally.
3. **Local Anchors**: Computes high-precision local rules (bounds) around a specific input point where the model's prediction remains stable.

Everything runs live in the browser on a synthetic 2D dataset, mapping out decision boundaries and rules dynamically.

## Tabs

- **Demos** — the three live methods, driven by sliders.
- **Slides** — a built-in presentation deck (the assignment's presentation requirement). It covers how the algorithms work and their innovations, how the generated code works, and how the project was built with GenAI. Navigate with the arrow keys or Space, click a dot to jump, and press **F** / **Present** for fullscreen. One slide is a live, clickable demo.
- **Story** — the narrative motivation for rule extraction.
- **How the code works** — a plain-language tour of the implementation.
- **Cheat sheet** — a comparison table of the methods.

## Getting Started

1. Set up a React application (e.g., via Vite).
2. Copy the interactive playground component (`RuleExtractionPlayground_6.jsx`) into the project as the main component (it `export default`s an `App`).
3. Run the application locally to interact with the visualizations and present the slides.
