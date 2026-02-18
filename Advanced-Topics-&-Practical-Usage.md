### Introduction

We already discussed about the fundamental Python and machine‑learning concepts, including NumPy arrays, signal processing features, sliding‑window segmentation, and the basics of convolutional neural networks. You also explored the **WhirDetective** codebase at a high level. In this document we dive deeper and cover how to **run** the code, interpret the results, understand the command‑line interface (CLI), and appreciate the safety and packaging features that make WhirDetective production ready. This document also introduces general concepts such as building robust CLIs with `argparse` and using **JSON Schema** to validate data formats.

### 1 Revisiting the Baseline Model and Data Pipeline

#### 1.1 Sliding‑window segmentation

WhirDetective transforms long multi‑channel sensor recordings into short, fixed‑size windows using a **sliding‑window** technique. Each window is treated as an independent training sample. The function `build_windowed_canonical_samples` in the data pipeline applies overlapping windows across all channels, yielding a dataset of shape `(num_windows, window_size)` with an optional step size (stride)[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/data/pipeline.py#:~:text=def%20build_windowed_canonical_samples%28%20,channel_signals%20must%20not%20be%20empty). The windowing process ensures that the CNN sees fixed‑length sequences even if the original recordings have variable lengths.

#### 1.2 Feature extraction recap

Within each window, the `SensorSetProjector` computes a series of **statistical and spectral features**. The feature names include mean, standard deviation, root‑mean‑square (RMS), peak‑to‑peak, absolute maximum, skewness, kurtosis, crest factor, impulse factor, spectral centroid norm, spectral entropy and spectral flatness[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/ml/sensor_projection.py#:~:text=_DEFAULT_FEATURE_NAMES%3A%20tuple,). These features summarise the time‑domain and frequency‑domain characteristics of the window and act as the CNN’s input. The underlying formulas include:

*   **RMS** (root‑mean‑square):  $\mathrm{RMS}(x) = \sqrt{ \frac{1}{N} \sum_{i=1}^{N} x_i^2 }$ 
*   **Peak‑to‑peak**: the difference between the maximum and minimum amplitude in the window
*   **Crest factor**: the ratio of the peak value to RMS
*   **Spectral entropy**: Shannon entropy of the normalised power spectrum
*   **Spectral flatness**: the ratio of the geometric mean to the arithmetic mean of the power spectrum

For a full list of formulas see lines 180–254 of `sensor_projection.py`[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/ml/sensor_projection.py#:~:text=def%20_as_valid_series%28raw_values%3A%20npt,finite%20values%22%29%20return%20series), and consult the MATLAB signal‑features reference for definitions of skewness, kurtosis and crest factor[mathworks.com](https://www.mathworks.com/help/predmaint/ug/signal-features.html#:~:text=Statistical%20Features).

#### 1.3 Baseline CNN architecture (three convolutional blocks)

The baseline model implemented in `ml/models.py` is a 1‑D convolutional neural network (`BaselineBearingCNN`) consisting of **three** convolutional blocks. Each block applies a 1‑D convolution, batch normalisation and a ReLU activation, followed by an adaptive average pooling layer and a fully connected classifier[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/ml/models.py#:~:text=self,Linear%2864%2C%20num_classes%29%2C). The original diagram in part 1 incorrectly showed only two blocks; the correct architecture is summarised in Fig. 1. Each convolutional layer progressively increases the number of feature maps (e.g. 32 → 64 → 128 filters). Adaptive average pooling compresses the temporal dimension to a fixed length irrespective of input size, and the flattened representation feeds into a linear layer that produces logits for each class. Temperature scaling and an abstention threshold are subsequently applied during calibration.

_Figure 1 – Baseline CNN architecture used in WhirDetective. Each of the three convolutional blocks consists of a 1‑D convolution followed by ReLU and batch normalisation. Adaptive average pooling reduces the feature length before a fully connected classifier produces class probabilities._

### 2 Running the Baseline Workflow via the CLI

WhirDetective exposes a set of **command‑line interfaces** under the `whirdetective` package. These interfaces allow you to build datasets, train and evaluate models, calibrate probabilities, enforce key performance indicator (KPI) gates, and produce deployable packages. All CLIs are implemented using Python’s `argparse` module, which the Python documentation describes as the recommended library for building user‑friendly command‑line interfaces[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=This%20tutorial%20is%20intended%20to,in%20the%20Python%20standard%20library). The library automatically generates help messages and handles positional and optional arguments[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=This%20tutorial%20is%20intended%20to,in%20the%20Python%20standard%20library), enabling self‑documenting tools.

#### 2.1 Preparing your environment

Before running the CLI tools, set up your environment:

1.  **Install dependencies.** You need Python ≥ 3.11 and packages such as NumPy and PyTorch. The repository’s `pyproject.toml` declares these dependencies[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/pyproject.toml#:~:text=dependencies%20%3D%20%5B%20,). A convenient way is to use a virtual environment:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install torch numpy
# optional: install project in editable mode
pip install -e /path/to/WhirDetective
```

2.  **Download datasets.** WhirDetective supports the **CWRU bearing dataset** and the **Paderborn dataset**. Place the raw data under `data/raw/cwru` or `data/raw/paderborn` within your workspace. For large datasets the CLI allows limiting the number of files or MAT entries via optional arguments (`--max-files`, `--max-archives`, etc.).
3.  **Confirm GPU availability.** If you plan to train on a GPU, verify that PyTorch detects CUDA. If not, training will fall back to the CPU.

#### 2.2 whirdetective‑runner: building, training and evaluating

The **`whirdetective-runner`** command orchestrates the baseline Step 4 workflow. Its core logic resides in `run_step4_from_args`[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runner.py#:~:text=parser.add_argument%28%20%22,%29%20return%20parser):

1.  **Dataset construction.** The command reads raw files, applies sliding‑window segmentation, computes the sensor features via `SensorSetProjector`, and packages them into a `BuiltCanonicalDataset`. It then performs a _grouped_ train/validation/test split, ensuring that each split contains a minimum number of distinct classes (see `min_train_classes`, `min_eval_classes` and `split_min_distinct_classes` options). The dataset fingerprint (SHA‑256 hash) is computed for traceability.
2.  **Training.** A `TrainerConfig` object encapsulates hyper‑parameters such as the number of epochs, batch size, learning rate and weight decay. The `BaselineTrainer` uses **balanced sampling** if enabled (weighted sampling to handle class imbalance). The CNN model is trained on the training split and evaluated on the validation split.
3.  **Calibration and abstention.** After training, the model is calibrated using temperature scaling. An abstention threshold is chosen to meet a target **coverage** (percentage of inputs where the model is confident enough to make a prediction). Coverage and selective accuracy metrics are computed using functions defined in `evaluation/metrics.py`[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/evaluation/metrics.py#:~:text=def%20compute_classification_metrics%28%20labels%3A%20npt,num_classes%20must%20be%20%3E%201)[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/evaluation/metrics.py#:~:text=def%20compute_calibration_metrics%28%20probabilities%3A%20npt,num_bins%20must%20be%20%3E%200).
4.  **KPI evaluation.** The CLI computes a set of KPI metrics (accuracy, macro recall, expected calibration error, coverage and selective accuracy) and checks them against minimum or maximum targets specified via `--kpi-min-*` and `--kpi-max-*` arguments. The resulting `kpi_report.json` contains both the target thresholds and the measured metrics[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runner.py#:~:text=built_dataset%3Dbuilt_dataset%2C%20trainer_config%3Dtrainer_config%2C%20abstention_threshold%3Dargs).
5.  **Model packaging and verification.** The trained model, calibration parameters, class names and metadata are saved into a package (see Section 5). The CLI then optionally verifies the package, ensuring that all expected files exist and their checksums match. It computes the model size and parameter count and evaluates a _release gate_ to enforce limits on model size, parameter count and inference latency[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runner.py#:~:text=model_version%20%3D%20f,missing%3D%7Blist%28verification.missing_files%29%7D%2C). Results are saved to `release_gate.json`.

After successful execution the CLI prints the paths to the artifacts:

```bash
$ whirdetective-runner \
    --dataset-name cwru \
    --dataset-root data/raw/cwru \
    --output-dir artifacts/step4-cwru \
    --epochs 12 --batch-size 32 --learning-rate 1e-3

model_card: artifacts/step4-cwru/model_card.json
kpi_report: artifacts/step4-cwru/kpi_report.json
run_report: artifacts/step4-cwru/run_report.json
release_gate: artifacts/step4-cwru/release_gate.json
kpi_passed: True
release_gate_passed: True
```

The exit code is `0` if all gates pass. You can instruct the CLI to return a non‑zero exit code if the KPI gate or release gate fails using `--fail-on-kpi` or `--fail-on-release-gate`.

**Inspecting the outputs.**

*   **model\_card.json** – a comprehensive summary of the model, including dataset fingerprint, architecture description, training parameters, per‑class metrics and calibration temperature.
*   **kpi\_report.json** – targets and evaluated KPI metrics. A `passed` flag indicates whether the model satisfies all thresholds.
*   **run\_report.json** – runtime information such as dataset sizes, class distribution, training duration and inference latency percentiles.
*   **release\_gate.json** – evaluation of the release gate, including model size (bytes), parameter count, measured latency, and whether the package verification and signature checks succeeded[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runner.py#:~:text=model_version%20%3D%20f,missing%3D%7Blist%28verification.missing_files%29%7D%2C).

#### 2.3 Useful CLI options

The table below summarises some key arguments of `whirdetective-runner`. Avoid long sentences in tables; only keywords and brief descriptions are provided.

| Option | Meaning/Allowed values | Default |
| --- | --- | --- |
| `--dataset-name` | Choose dataset adapter: `cwru` or `paderborn` | `cwru` |
| `--dataset-root` | Path to raw dataset (relative to workspace root) | `data/raw/cwru` |
| `--output-dir` | Directory to write artifacts | `artifacts/step4` |
| `--window-size` | Sliding‑window length (samples) | `256` |
| `--step-size` | Sliding‑window stride | `128` |
| `--train/val/test-ratio` | Proportions for dataset splits | `0.7/0.15/0.15` |
| `--epochs` | Number of training epochs | `12` |
| `--batch-size` | Mini‑batch size | `32` |
| `--learning-rate` | Adam optimiser learning rate | `0.001` |
| `--balanced-sampling` | Use weighted sampling to handle class imbalance | `True` |
| `--abstention-threshold` | Initial confidence threshold for abstention | `0.7` |
| `--kpi-min-accuracy` | Minimum acceptable accuracy for KPI gate | `0.80` |
| `--kpi-max-ece` | Maximum expected calibration error | `0.20` |
| `--release-max-model-size-bytes` | Maximum allowed model size | \- |

For more options run `whirdetective-runner --help`. Thanks to `argparse`, the CLI automatically displays a comprehensive help message describing each argument and default[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=,get%20a%20nice%20help%20message).

### 3 Understanding and Developing CLIs with `argparse`

All WhirDetective CLIs follow a similar pattern: a `build_parser()` function declares arguments and a `main()` function parses arguments and calls a workflow function. This pattern leverages Python’s `argparse` library. The official `argparse` tutorial notes that it is the **recommended command‑line parsing module in the Python standard library**[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=This%20tutorial%20is%20intended%20to,in%20the%20Python%20standard%20library) and that it automatically generates helpful usage and help text[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=,get%20a%20nice%20help%20message).

#### 3.1 Key concepts of `argparse`

The library distinguishes **positional** arguments (identified by position) and **optional** arguments (prefixed by `-`/`--`). It also generates a `--help` option for free[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=,get%20a%20nice%20help%20message). Each argument can specify a type converter (e.g. `int`), allowed choices, default values, and help text.

Here is a minimal CLI that echoes a string:

```python
import argparse

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Echo a message")
    parser.add_argument("message", help="Text to echo")  # positional argument
    parser.add_argument("--uppercase", action="store_true", help="Convert to upper case")
    return parser

def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    msg = args.message.upper() if args.uppercase else args.message
    print(msg)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

Running this script demonstrates `argparse` features: `python script.py hello` prints `hello`, while `python script.py hello --uppercase` prints `HELLO`, and `--help` displays a structured usage message.

#### 3.2 Extending WhirDetective CLI

To add your own CLI command to WhirDetective:

1.  Create a new file under `src/whirdetective/cli` (e.g. `mycmd.py`).
2.  Define a `build_parser()` function that declares your options.
3.  Implement a `main(argv: Sequence[str] | None = None) -> int` function that parses the arguments and performs the desired work.
4.  Add an entry point in `pyproject.toml` under `[project.scripts]` so the command is installed as a console script.

Following this pattern ensures that your CLI benefits from consistent argument handling and automatically generated help text. You can refer to `runner.py`, `runtime_freeze.py` and `edgeos_export.py` for examples of complex argument sets and nested workflows. When adding arguments, include meaningful `help` descriptions – the Python documentation emphasises that helpful `--help` messages allow users to discover how a program works without reading its source[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=,by%20reading%20its%20help%20text).

### 4 Sign‑Off and Runtime Freeze Workflows

#### 4.1 whirdetective‑signoff

Regulatory or benchmark requirements may demand that multiple datasets and tasks are evaluated together. The `whirdetective-signoff` command implements the **required Step 4 benchmark sign‑off**. It runs the diagnosis workflow on both the **CWRU** and **Paderborn** datasets and the prognostics baseline on the **XJTU‑SY** dataset. Each track has its own configuration (maximum files, number of epochs, etc.), and the CLI enforces more stringent class‑coverage requirements (e.g. at least four distinct classes in CWRU)[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/signoff.py#:~:text=parser%20%3D%20build_parser,mkdir%28parents%3DTrue%2C%20exist_ok%3DTrue). It produces a combined report (`step4_required_signoff.json`) summarising whether each track met its KPI gate[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/signoff.py#:~:text=cwru_artifacts,). If any track fails and `--fail-on-signoff` is set, the command exits with a non‑zero status.

#### 4.2 whirdetective‑runtime‑freeze

After model training and evaluation, you might want to freeze a release candidate with additional runtime qualifications. The `whirdetective-runtime-freeze` CLI performs a **controlled runtime qualification and freeze**. It expects that you have already run the Step 4 workflows for CWRU and Paderborn (and optionally produced an XJTU prognostics report). The CLI:

1.  Checks that the KPI and release gates passed for both CWRU and Paderborn by reading the corresponding JSON reports (see `_check_bool_json_gate`)[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=failed_checks%3A%20list).
2.  Verifies that a preflight report confirms dataset availability and CUDA support[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=def%20_check_preflight_report%28path%3A%20Path%29%20,), and that a pilot progress file indicates that all required tracks have been completed[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=def%20_check_pilot_progress%28path%3A%20Path%29%20,values%2C%20%7D%2C).
3.  Optionally runs EdgeOS **runtime test suites** (such as ML inference tests) via the `forte_test` executable; logs are stored in the freeze directory[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=def%20_run_forte_suite%28,started).
4.  Copies the training package into a **freeze directory** and generates a `freeze_manifest.json` containing SHA‑256 hashes and sizes for each file[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=freeze_manifest_path%20%3D%20freeze_dir%20%2F%20,8%22%2C). The freeze manifest ensures reproducibility and supports signature verification.

The CLI outputs the paths to the freeze directory, sign‑off reports and freeze manifest. If any gate fails and `--fail-on-gate` is set, the program returns a non‑zero exit code.

### 5 Exporting a Deployable Package & Safety Features

#### 5.1 whirdetective‑edgeos‑export

To deploy the trained model on a constrained device (e.g. BootCtrl EdgeOS), the model must be converted to a **TensorFlow Lite** (TFLite) format and packaged with calibration and metadata. The `whirdetective-edgeos-export` command performs this packaging. It accepts a **source package directory** containing a frozen diagnosis package (with `model_state_dict.pt`, `inference_config.json`, `calibration.json`, etc.) and a **model blob** (the TFLite file)[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/edgeos_export.py#:~:text=%40dataclass%28frozen%3DTrue%2C%20slots%3DTrue%29%20class%20EdgeosExportArtifacts%3A%20,one%20controlled%20EdgeOS%20export%20execution). The CLI reads the source manifest to determine class names, input channels and dataset fingerprint[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/edgeos_export.py#:~:text=source_classification%20%3D%20source_manifest.get%28,name%29%20for%20name%20in%20class_names_raw). It also enforces that the KPI and release gates passed for the source package unless you override `--require-kpi-pass` or `--require-release-gate-pass`[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/edgeos_export.py#:~:text=source_kpi_report%20%3D%20source_dir%20%2F%20,passed).

When building the new package, the CLI writes a fresh manifest containing file entries (with SHA‑256 hashes), temperature and abstention threshold, class names, input channels, dataset fingerprint and other metadata[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/edgeos_export.py#:~:text=model_id%20%3D%20str%28args,model_version%20must%20not%20be%20empty). Optionally a **manifest signature** can be generated using an HMAC‑SHA256 secret. The resulting package is suitable for deployment on EdgeOS.

#### 5.2 Release gates, verification and safety

Across all workflows WhirDetective incorporates multiple **safety checks** to prevent accidental deployment of under‑performing or corrupted models:

*   **KPI gate** – ensures that accuracy, macro recall, expected calibration error, coverage and selective accuracy meet specified thresholds[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runner.py#:~:text=built_dataset%3Dbuilt_dataset%2C%20trainer_config%3Dtrainer_config%2C%20abstention_threshold%3Dargs). The expected calibration error (ECE) measures how closely predicted probabilities match observed frequencies[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/evaluation/metrics.py#:~:text=def%20compute_calibration_metrics%28%20probabilities%3A%20npt,num_bins%20must%20be%20%3E%200). Models with high ECE are considered poorly calibrated.
*   **Release gate** – enforces constraints on model size, parameter count and inference latency. It also verifies that package files exist and their checksums match[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runner.py#:~:text=model_version%20%3D%20f,missing%3D%7Blist%28verification.missing_files%29%7D%2C).
*   **Package verification** – compares the manifest to the actual files and optionally checks a HMAC signature to ensure integrity and authenticity. The `verify_edge_model_package` function raises errors if files are missing or checksums mismatch[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runner.py#:~:text=signing_key_env_var%3Dargs.manifest_signing_key_env%2C%20%29%20edgeos_manifest_payload%20%3D%20json.loads%28model_artifacts.edgeos_manifest_path.read_text%28encoding%3D%22utf,missing%3D%7Blist%28verification.missing_files%29%7D%2C).
*   **Runtime qualification** – running the EdgeOS test suites through `whirdetective-runtime-freeze` ensures that the model behaves correctly on the target operating system[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=def%20_run_forte_suite%28,started).

These gates are part of a safety‑by‑design approach: releasing a model is permitted only if it meets performance requirements, passes integrity checks and runs without errors on the target platform. In a production environment, additional policies (such as anomaly detection or human‑in‑the‑loop approvals) could be layered on top.

### 6 Understanding JSON Schema & Model Manifests

#### 6.1 What is JSON Schema?

**JSON Schema** is a vocabulary for annotating and **validating JSON documents**. The official JSON Schema tutorials describe it as a way to specify the structure, constraints and data types of JSON data[json-schema.org](https://json-schema.org/learn/getting-started-step-by-step#:~:text=JSON%20Schema%20is%20a%20vocabulary,of%20creating%20a%20JSON%20Schema). After defining a schema, you can use a validator to verify that a JSON document conforms to the expected structure[json-schema.org](https://json-schema.org/learn/getting-started-step-by-step#:~:text=JSON%20Schema%20is%20a%20vocabulary,of%20creating%20a%20JSON%20Schema). A schema can constrain values (e.g. a string or integer type), define required properties, and describe nested objects[json-schema.org](https://json-schema.org/learn/getting-started-step-by-step#:~:text=Create%20a%20schema%20definition). These constraints reduce ambiguity and ensure data integrity[json-schema.org](https://json-schema.org/learn/getting-started-step-by-step#:~:text=metadata,a%20set%20of%20JSON%20data).

JSON Schema documents themselves are JSON objects. They often include metadata keys such as `$schema` (declaring the standard version) and `$id` (a unique URI for the schema). The `type` keyword specifies the allowed data type, and the `properties` object defines the expected keys and their sub‑schemas[json-schema.org](https://json-schema.org/learn/getting-started-step-by-step#:~:text=Create%20a%20schema%20definition). Many languages provide validators that read a schema and check an instance against it.

#### 6.2 Schemas in WhirDetective

WhirDetective uses schemas implicitly to validate JSON outputs:

*   **EdgeOS model manifest.** The file `edgeos_model_manifest.json` describes the input channels, class names, calibration parameters, dataset fingerprint, model ID/version and additional metadata. The function `validate_edgeos_model_manifest` checks that this manifest satisfies the expected structure and required fields (e.g. `classification.class_names` must contain at least two classes[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/edgeos_export.py#:~:text=source_classification%20%3D%20source_manifest.get%28,contain%20at%20least%202%20classes)). The validator raises errors if required fields are missing.
*   **Freeze manifest.** The freeze workflow writes `freeze_manifest.json` with a list of files, SHA‑256 hashes and sizes[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=freeze_manifest_path%20%3D%20freeze_dir%20%2F%20,8%22%2C). Downstream tools can verify this manifest to detect tampering.
*   **KPI and release reports.** Although the code does not explicitly define JSON Schemas for these reports, their structure follows a consistent schema (e.g. `{"targets": {...}, "evaluation": {...}}`), and gating functions access nested keys using a defined key path[raw.githubusercontent.com](https://raw.githubusercontent.com/MehranKianiHub/WhirDetective/main/src/whirdetective/cli/runtime_freeze.py#:~:text=def%20_check_bool_json_gate%28%20,%7D%20current%20%3D%20current%5Bkey). When designing your own reports, defining an explicit JSON Schema ensures that all consumers interpret the data consistently.

If you plan to extend WhirDetective or integrate it into a larger system, consider defining formal JSON Schemas for your custom outputs. Schema validation can catch errors early, provide documentation and assist with code generation.

### 7 Extending and Customising WhirDetective

WhirDetective’s modular design makes it a strong base for research or industrial projects. Here are suggestions for going beyond the baseline implementation:

1.  **Customising the CNN architecture.** You can subclass `BaselineBearingCNN` to change the number of filters, add more convolutional blocks, incorporate dropout or residual connections, or switch to other architectures (e.g. recurrent or attention‑based networks). Keep in mind that the release gate imposes limits on model size and latency; increasing complexity may require adjusting the gate thresholds.
2.  **Adding new features.** Extend `SensorSetProjector` by defining additional feature extractors (e.g. frequency‑band power, envelope analysis, or wavelet coefficients). Ensure that each new feature returns a scalar per channel so that the feature vector has fixed length.
3.  **Supporting new datasets.** Create functions similar to `build_cwru_canonical_dataset` or `build_paderborn_canonical_dataset` that parse raw files, apply sliding windows and project sensors to features. Register your dataset name in the CLI choices.
4.  **Implementing custom KPIs or gates.** If your application has different performance requirements, modify `evaluate_step4_kpis` to compute additional metrics and adapt `evaluate_release_gate` with new thresholds. Transparent reporting via JSON files makes it easy to audit models.
5.  **Extending CLI commands.** Add subcommands for data exploration, model comparison, or hyper‑parameter tuning. Use the `argparse` patterns shown earlier to maintain consistency and self‑documentation. Consider adding JSON Schema validation for any new outputs.

### 8 Conclusion

This second part of the WhirDetective course equipped you with the practical skills needed to run the project’s CLIs, interpret the generated artifacts, understand the underlying safety gates and packaging steps, and appreciate the importance of formal data validation. We revisited the baseline CNN architecture and corrected the diagram to show **three convolutional blocks**, explained how `argparse` helps build robust CLIs[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=This%20tutorial%20is%20intended%20to,in%20the%20Python%20standard%20library)[docs.python.org](https://docs.python.org/3/howto/argparse.html#:~:text=,get%20a%20nice%20help%20message), and introduced JSON Schema as a tool for ensuring data integrity and clarity[json-schema.org](https://json-schema.org/learn/getting-started-step-by-step#:~:text=JSON%20Schema%20is%20a%20vocabulary,of%20creating%20a%20JSON%20Schema)[json-schema.org](https://json-schema.org/learn/getting-started-step-by-step#:~:text=Create%20a%20schema%20definition). Armed with these insights, you should be able not only to use WhirDetective’s existing workflows but also to extend and tailor them to new applications.

The course contains a corrected diagram of the baseline CNN architecture with three convolutional blocks. If you open the report, you’ll find detailed explanations of how to use the CLI, interpret the KPI and release gate outputs, develop your own CLI commands with `argparse`, ensure safety via gating and runtime freeze, understand JSON Schema, and extend WhirDetective further.

Let me know if you need any adjustments or further elaboration!

---