"""Utilities for reading 'generic' physiological BIDS data."""

import json

import numpy as np
from mne.utils import _validate_type


def _onsets_to_seconds(onset, timestamps, sfreq):
    """Convert device-timestamp onsets to seconds on the time axis of the samples.

    Each onset is mapped onto its (fractional) sample position via the
    timestamp column and divided by the sampling frequency. Thus onsets and
    samples share one time axis, including any clock correction contained in
    ``SamplingFrequency``. Rows without a timestamp (e.g. inserted grid
    samples) are skipped; onsets outside the recording are extrapolated.
    """
    samples = np.flatnonzero(np.isfinite(timestamps))
    stamps = timestamps[samples]
    onset = np.asarray(onset, dtype=float)
    position = np.interp(onset, stamps, samples)
    # np.interp clamps at the edges; extrapolate linearly instead
    slope = (samples[-1] - samples[0]) / (stamps[-1] - stamps[0])
    before, after = onset < stamps[0], onset > stamps[-1]
    position[before] = samples[0] + (onset[before] - stamps[0]) * slope
    position[after] = samples[-1] + (onset[after] - stamps[-1]) * slope
    return position / sfreq


def _read_physioevents(bids_path, ch_names="auto"):
    """Read a ``*_physioevents.tsv(.gz)`` sidecar and return annotation kwargs.

    Parameters
    ----------
    bids_path : mne_bids.BIDSPath
        Path that resolves to one physio recording (e.g. ``recording-eye1``).
    ch_names : tuple of str | list of str | None | "auto"
        Channel names to associate with each event annotation. If ``"auto"``,
        channel names are inferred from the corresponding ``*_physio.json``
        sidecar ``"Columns"`` key exactly as provided. If ``None``, no specific
        channel names will be associated with the annotations.

    Returns
    -------
    annot_kwargs : dict of ndarray
        Keyword arguments suitable for ``mne.Annotations(**annot_kwargs)``.
    """
    from mne_bids.read import _make_annotation_kwargs
    from mne_bids.tsv_handler import _from_tsv

    encoding = "utf-8-sig"

    _validate_type(ch_names, (list, tuple, str, type(None)), item_name="ch_names")

    # Make annotations channel-agnostic
    if ch_names is None:
        ch_names = tuple()
    # Pull names from TSV file. Assumes MNE ch_names are identical to these column names
    elif ch_names == "auto":
        physio_json_fpath = bids_path.find_matching_sidecar(
            suffix="physio", extension=".json"
        )
        physio_sidecar = json.loads(physio_json_fpath.read_text(encoding=encoding))
        ch_names = tuple(physio_sidecar.get("Columns", []))
    # MNE channel names were passed in from the call site
    else:
        ch_names = tuple(ch_names)

    events_fname = bids_path.find_matching_sidecar(
        suffix="physioevents",
        extension=".tsv.gz",
    )

    events = _from_tsv(events_fname)
    events.setdefault("duration", ["0"] * len(events["onset"]))  # optional column
    annot_kwargs, _ = _make_annotation_kwargs(events, events_fname)
    physio_sidecar = json.loads(
        bids_path.find_matching_sidecar(suffix="physio", extension=".json").read_text(
            encoding=encoding
        )
    )
    events_json = events_fname.with_suffix("").with_suffix(".json")
    source = json.loads(events_json.read_text(encoding=encoding))["OnsetSource"]
    sfreq = physio_sidecar["SamplingFrequency"]
    if source == "n/a":  # sample indices
        annot_kwargs["onset"] = annot_kwargs["onset"] / sfreq
    else:  # values of a column of the physio file, e.g. device timestamps
        timestamps = np.asarray(_from_tsv(bids_path.fpath, dtypes=float)[source])
        annot_kwargs["onset"] = _onsets_to_seconds(
            annot_kwargs["onset"], timestamps, sfreq
        )
    n_annots = len(annot_kwargs["onset"])
    if ch_names:
        # This is the best way I could work out to create a 1D array of tuples
        tuples = [ch_names] * n_annots
        arr = np.empty(len(tuples), dtype=object)
        arr[:] = tuples
        annot_kwargs["ch_names"] = arr

    return annot_kwargs
