# CLI Tools

Command-line interface tools for running detection, debugging, exporting logs, and profiling the pipeline.

## Available Commands

### `detect` - Main Detection Pipeline

Run the unusual object detection pipeline on video files or webcam streams.

**Usage**:
```bash
python -m src.cli.detect [OPTIONS]
```

**Options**:
- `--input PATH`: Video file path or webcam device ID (0, 1, ...)  
  *Required*
  
- `--output PATH`: Output video file path (annotated)  
  *Optional* - If omitted, no output video is saved
  
- `--config PATH`: Configuration YAML file  
  *Default*: `configs/default.yaml`
  
- `--show`: Display annotated video in window  
  *Flag*
  
- `--enable-logging`: Enable detection event logging  
  *Flag*
  
- `--log-path PATH`: Event log file path  
  *Default*: `logs/detections.json`
  
- `--camera-id TEXT`: Camera identifier for metadata  
  *Default*: `cam_default`
  
- `--batch-size INT`: Batch size for GPU inference  
  *Default*: From config file

**Examples**:

```bash
# Process video file with default config
python -m src.cli.detect --input video.mp4 --output annotated.mp4

# Real-time webcam with visualization
python -m src.cli.detect --input 0 --show

# With event logging enabled
python -m src.cli.detect \
    --input surveillance.mp4 \
    --enable-logging \
    --log-path logs/surveillance_$(date +%Y%m%d_%H%M%S).json \
    --camera-id cam_lobby

# Jetson NX optimized config
python -m src.cli.detect \
    --input /dev/video0 \
    --config configs/jetson_nx.yaml \
    --enable-logging

# RTX 2060 high-performance mode
python -m src.cli.detect \
    --input video.mp4 \
    --config configs/rtx2060.yaml \
    --batch-size 4 \
    --output output.mp4
```

**Output**:
- Annotated video (if `--output` specified)
- Event log JSON (if `--enable-logging`)
- FPS and frame count statistics printed to console

**Contract**:
- Processes all frames in video sequentially
- Creates output directories if they don't exist
- Flushes event log on graceful exit (Ctrl+C supported)

**Limitations**:
- No frame skipping (processes every frame)
- No automatic log rotation
- Single-threaded processing (no pipeline parallelism)

---

### `export` - Export Detection Logs

Convert detection event logs to standardized JSON/CSV formats for external integration.

**Usage**:
```bash
python -m src.cli.export [OPTIONS]
```

**Options**:
- `--input PATH`: Input event log file (JSON)  
  *Required*
  
- `--output PATH`: Output file path  
  *Required*
  
- `--format {json,csv}`: Export format  
  *Default*: `json`
  
- `--min-weirdness FLOAT`: Filter events below weirdness threshold  
  *Default*: `0.0` (no filtering)
  
- `--camera-id TEXT`: Filter by camera ID  
  *Optional*
  
- `--no-metadata`: Omit metadata section in JSON export  
  *Flag*

**Examples**:

```bash
# Export to JSON with schema v1.0.0
python -m src.cli.export \
    --input logs/detections.json \
    --output exports/detections.json \
    --format json

# Export to CSV
python -m src.cli.export \
    --input logs/detections.json \
    --output exports/detections.csv \
    --format csv

# Filter high-weirdness events only
python -m src.cli.export \
    --input logs/surveillance_20241015.json \
    --output reports/unusual_events.json \
    --format json \
    --min-weirdness 0.8

# Export by camera ID
python -m src.cli.export \
    --input logs/multi_camera.json \
    --output exports/cam_lobby.csv \
    --format csv \
    --camera-id cam_lobby

# JSON without metadata header
python -m src.cli.export \
    --input logs/detections.json \
    --output exports/events_only.json \
    --format json \
    --no-metadata
```

**Output**:
- Exported JSON or CSV file
- Console summary: event count, file size, filtered count

**Contract**:
- Validates input log file exists
- Creates output directory if needed
- Atomic write (temp file + rename)
- Sorts events chronologically before export

**Limitations**:
- Loads all events into memory (not streaming)
- No format validation of input log (assumes valid JSON)
- No deduplication of events

---

### `debug` - Debug Visualization Tool

Generate debug visualizations for pipeline stages (pose, hand crops, embeddings, etc.).

**Usage**:
```bash
python -m src.cli.debug [OPTIONS]
```

**Options**:
- `--input PATH`: Video file path  
  *Required*
  
- `--output-dir PATH`: Output directory for debug images  
  *Default*: `debug_output/`
  
- `--config PATH`: Configuration YAML  
  *Default*: `configs/default.yaml`
  
- `--frames INT`: Number of frames to process  
  *Default*: `10`
  
- `--visualize {pose,hands,embeddings,montage,all}`: Visualization type  
  *Default*: `all`

**Examples**:

```bash
# Generate debug output for first 10 frames
python -m src.cli.debug --input video.mp4

# Pose visualization only
python -m src.cli.debug \
    --input video.mp4 \
    --visualize pose \
    --frames 5

# Full montage with all pipeline stages
python -m src.cli.debug \
    --input test_videos/sample.mp4 \
    --visualize montage \
    --output-dir debug_output/sample/

# Process 50 frames for embedding analysis
python -m src.cli.debug \
    --input surveillance.mp4 \
    --visualize embeddings \
    --frames 50
```

**Output**:
- `debug_output/{frame_id}_pose.jpg`: Pose skeleton overlay
- `debug_output/{frame_id}_hands.jpg`: Hand crop regions
- `debug_output/{frame_id}_montage.jpg`: Multi-stage visualization
- `debug_output/embeddings_tsne.png`: t-SNE embedding plot (if `--visualize embeddings`)

**Contract**:
- Saves all debug images to output directory
- Creates subdirectories if needed
- Prints progress for long-running visualizations

**Limitations**:
- Processes frames sequentially (no parallelism)
- Memory usage scales with `--frames` count
- t-SNE visualization requires ≥30 frames

---

### `profile` - Performance Profiling Tool (Phase 7 - T065)

*Coming soon - generates detailed latency reports for each pipeline module*

**Planned Usage**:
```bash
python -m src.cli.profile \
    --input video.mp4 \
    --config configs/jetson_nx.yaml \
    --output benchmarks/profile_20241015_103045.csv
```

**Planned Output**:
- Per-module latency statistics (mean, std, p95, max)
- CSV file with frame-by-frame breakdown
- Console table with performance summary

---

## Architecture

All CLI tools follow a common structure:

```
src/cli/{command}.py
│
├── parse_arguments()  # argparse configuration
├── validate_inputs()  # Pre-flight checks
├── main()             # Core logic
└── if __name__ == "__main__"
```

### Error Handling

All CLI tools implement graceful error handling:

- **Invalid inputs**: Print error message and exit with code 1
- **Missing files**: Create directories automatically or fail fast
- **Keyboard interrupt (Ctrl+C)**: Flush buffers and cleanup gracefully
- **Pipeline errors**: Log error, save partial results, exit with code 2

### Logging

CLI tools use standard Python logging:

```python
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
```

**Log levels**:
- `INFO`: Progress updates, frame counts, FPS
- `WARNING`: Non-fatal issues (e.g., failed pose estimation on 1 frame)
- `ERROR`: Fatal errors requiring user intervention

---

## Configuration

CLI tools load YAML configuration files:

```yaml
# configs/default.yaml
device: cpu
batch_size: 1

person_detector:
  model_path: models/yolov8n.pt
  conf_threshold: 0.25

classifier:
  model_path: models/mobilenetv3_small.onnx
  confidence_threshold: 0.6

# ... (see full configs in configs/ directory)
```

Override config values via CLI arguments when possible (e.g., `--batch-size`).

---

## Testing

CLI tools tested via integration tests:

```bash
# Test detect command
pytest tests/integration/test_cli_detect.py

# Test export command
pytest tests/integration/test_cli_export.py

# Test debug command
pytest tests/integration/test_cli_debug.py
```

Manual smoke testing checklist:

- [ ] `detect` runs on test video without errors
- [ ] `detect --show` displays live window
- [ ] `detect --enable-logging` creates log file
- [ ] `export --format json` produces valid JSON
- [ ] `export --format csv` produces valid CSV
- [ ] `export --min-weirdness 0.8` filters correctly
- [ ] `debug --visualize all` generates expected outputs

---

## Development

### Adding a New CLI Command

1. Create `src/cli/{command}.py`:
```python
import argparse
from pathlib import Path

def parse_arguments():
    parser = argparse.ArgumentParser(description="Command description")
    parser.add_argument("--input", type=Path, required=True)
    # ... add arguments
    return parser.parse_args()

def main():
    args = parse_arguments()
    # ... implementation

if __name__ == "__main__":
    main()
```

2. Add entry point to `src/cli/__init__.py`:
```python
from .detect import main as detect_main
from .export import main as export_main
from .your_command import main as your_command_main
```

3. Update `src/cli/__main__.py` for `python -m src.cli.{command}` support

4. Add integration tests in `tests/integration/test_cli_{command}.py`

5. Document in this README

---

## See Also

- [Pipeline Modules](../pipeline/README.md): Core detection modules used by CLI
- [Utilities](../utils/README.md): Export, validation, and logging utilities
- [Configuration Guide](../../specs/001-build-a-prototype/quickstart.md#configuration): YAML config options
