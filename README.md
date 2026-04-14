# EEG FIF Browser

Dash app for browsing subject folders under
`insert_your_data_folder_here`, selecting `.fif`
recordings, and previewing a standard neonatal bipolar EEG montage loaded with `mne`.
The dashboard includes a 60 Hz notch filter toggle, enabled by default.
If a subject-level `*_sz_times.npy` file is present, seizure intervals are shown for the selected
recording on the preview slider and EEG plot.

## Run

```bash
./.venv/bin/python main.py
```

Then open `http://127.0.0.1:8050`.

## Optional configuration

- `HEAL_FIF_ROOT`: override the default mounted FIF directory.
- `HEAL_DASH_HOST`: change the bind host.
- `HEAL_DASH_PORT`: change the port.
