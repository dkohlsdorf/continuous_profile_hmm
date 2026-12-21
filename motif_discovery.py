"""
motif_discovery.py

Two subcommands:

  train -- fit a profile HMM motif model from CSV-bounded candidate
  regions in one recording (e.g. L2.csv/L2.wav, where L2.csv has
  `starts,stops` sample offsets into L2.wav bounding each full motif
  candidate):

    1. embed every candidate (no NOISE-classification filtering -- the
       candidate boundaries are already given, so every analysis window
       inside [start, stop) is kept)
    2. thin the candidate pool with DTW hierarchical k-medoid filtering
       (density-driven, stops splitting a branch once its children stop
       getting tighter -- no target count/fraction to set)
    3. run the same BIC-driven match-state / sub-model sweep used by
       processing.py to fit a profile HMM on the filtered pool
    4. decode every candidate (the full, unfiltered pool) against the
       final model and write, per candidate, which sub-model it matched

  find -- given a model `train` produced, search a (potentially large,
  unbounded) recording for occurrences of its motifs: embed the whole
  file continuously, Viterbi-decode it in one pass, and read off every
  B..E span the path visits as one motif hit, labeled by which
  sub-model it matched. This falls out of the profile HMM's own
  topology for free -- the E->J->B loop-back already exists so a
  single decode can walk through any number of motif occurrences
  separated by background (N/J/C), so "search" is not a new algorithm,
  just reading segments back off a path the same way
  lib_phmm.visualization.extract_match_wav already does for plotting.

Unlike processing.py's --motif-mode-filtered (which decodes every
candidate against its parent *file's* full embedding sequence so the
flank states can absorb the surrounding non-motif audio), there is no
broader file context here to model -- each candidate's own embedding
sequence stands in for both the exemplar material (compressed into
per-column Gaussians) and the sequence that gets Viterbi-decoded /
scored against the final model.

Because there's no surrounding noise for the model to learn N/C flank
dwell from, estimate_transitions() would otherwise collapse nn/cc to a
1-2 frame dwell (see lib_phmm/phmm_utils.py's _smoothed_with_prior
docstring) -- --flank-dwell-frames/--flank-alpha instead give N/C a
prior expected dwell on the order of a real candidate length.

The fitted ProfileHMM (a pybind11 object) is pickled directly --
Gaussian/FlankTransitions/ProfileHMM all carry __getstate__/__setstate__
(see profile_hmm_bindings.cpp), so `pkl.load()` on the output file
hands back a live, ready-to-decode model:

    with open(output_dir/"phmm_l2.pkl", "rb") as f:
        record = pkl.load(f)
    score, path = lib_phmm.profile_hmm.viterbi(sequence, record["hmm"])

If that model pickle already exists in output_dir, it's loaded instead
of re-running DTW filtering + the sweep (delete it, or pass a different
--model-name, to force a recompute). Candidate embeddings are cached
the same way, in candidates.pkl.

Besides the model pickle and metrics.csv, `train` also writes:
  - submodel_assignments.csv: one row per candidate (start, stop,
    which sub-model its Viterbi path matched most, its normalized fit
    score) -- submodel_id is -1 if the path visited no match state.
  - submodel_<n>.wav: one file per sub-model id, the raw audio of every
    candidate assigned to it concatenated back to back.

`find` writes:
  - motif_hits.csv: one row per detected motif occurrence (which
    sub-model, start/stop in samples and seconds, length in frames,
    mean_emission_score/mean_noise_score/mean_llr_score,
    classification/classification_confidence/whistle_direction -- see
    extract_motif_segments()). mean_noise_score/mean_llr_score are only
    populated when --noise-wav is given; classification/
    classification_confidence come from the Whisper model's own
    classifier head (majority vote + agreement fraction over the hit's
    matched frames, always populated) -- BURST/ECHO/WHISTLE/NOISE, with
    the model's raw UP/DOWN labels pooled into WHISTLE since a real
    whistle's frames legitimately split between the two. whistle_direction
    (UP/DOWN/mixed) recovers that split, populated only when
    classification is WHISTLE.
  - submodel_<n>_hits.wav: one file per sub-model id, the raw audio of
    every hit for it concatenated back to back, with --hit-gap-seconds
    of silence between consecutive hits (default 0.5s) so occurrence
    boundaries are audible/visible instead of every hit running
    seamlessly into the next. Any submodel_*_hits.wav left in
    output_path from a prior find run against the same output_path is
    cleared first, so re-running (e.g. against cached embeddings.pkl
    with different --noise-* settings) doesn't mix stale clips from the
    old run with fresh ones.
  - embeddings.pkl: cached (embeddings, classifications, step_samples,
    sample_rate, class_probs) for the whole file, since embedding a large recording end to end is
    the slow part here (no candidates.pkl equivalent to reuse -- this is
    a continuous scan, not per-candidate slices) and you'll often want
    to try more than one model against the same target file. A cache
    written before classifications were added is a 2-tuple and won't
    unpack against this -- delete it to force a recompute. A cache written
    before class_probs were added (a 4-tuple) still loads; only
    extend-candidates --viterbi-smoothing needs class_probs.

Usage:
    python motif_discovery.py train L2.csv L2.wav output_dir
    python motif_discovery.py train L2.csv L2.wav output_dir --model-name phmm_l2.pkl
    python motif_discovery.py find output_dir/phmm_l2.pkl target.wav search_dir --verbose
"""
import argparse
import datetime
import json
import math
import os
import time
import wave
import pickle as pkl
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from joblib import Parallel, delayed

# lib_phmm.signals.process() calls Whisper's CPU-side feature extractor once
# per analysis window -- tens of thousands of times for a long recording.
# Left uncapped, torch/OMP/MKL each size their thread pool to every visible
# core, so a many-core host turns that into thousands of oversized
# thread-pool spin-ups for ~0.1s of real work each, which is a well-known
# way to bloat RSS via glibc's per-thread malloc arenas -- this is what
# OOM-killed a 75,259-window file on a RunPod worker (return code -9).
# Reads OMP_NUM_THREADS (set in the serverless Dockerfile) so the container
# is the single source of truth for the number; defaults to 4 when running
# outside it, e.g. locally.
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))

from lib_phmm.config import CONFIG, EMBEDDING_MODELS, DEFAULT_EMBEDDING_MODEL, embedding_band
from lib_phmm.model import load_embedding_model
from lib_phmm.signals import load_filtered_waveform, process, classify, class_probabilities, LABEL_MAP
from lib_phmm import viterbi_smoothing
from lib_phmm.phmm_utils import sweep_one_state_count, score_all_as_submodels, make_hmm, decode_all, best_fit, dwell_to_prior_mean, filter_candidates_by_medoid, cap_members, VARIANCE_MODES, VAR_FLOOR
from lib_phmm.metrics import build_msa_from_paths, compute_all_metrics, metrics_to_dataframe
import lib_phmm.profile_hmm as phmm

from sklearn.mixture import GaussianMixture, BayesianGaussianMixture

MAX_MATCH  = 5
MAX_STATES = 32
MIN_STATES = 3
# Cap on the DTW medoid filter's pool -- see --dtw-max-candidates. Around
# the ~7k-candidate pools it has been run on directly (~17 min locally).
DTW_MAX_CANDIDATES = 7500


def wav_num_samples(wav_path):
    """Frame count straight from the WAV header -- no decode, so this is
    fast even on a multi-hour file (unlike load_filtered_waveform)."""
    with wave.open(str(wav_path), 'rb') as f:
        return f.getnframes()


def filtered_spans(csv_path, n_samples):
    """
    (start, stop) sample-offset spans from csv_path that survive the
    same short-candidate filter load_candidates() applies, in the same
    order -- so this regenerates the span list load_candidates() would
    have produced without needing candidates.pkl to store it, as long as
    it's called with the same n_samples (from wav_num_samples on the
    same wav_path) both times.
    """
    df = pd.read_csv(csv_path)
    window = CONFIG['window_size_samples']
    spans, skipped = [], 0
    for start, stop in zip(df['starts'], df['stops']):
        start, stop = int(start), min(int(stop), n_samples)
        if stop - start < window:
            skipped += 1
            continue
        spans.append((start, stop))

    if skipped:
        print(f"Skipped {skipped}/{len(df)} candidates shorter than one analysis window ({window} samples)")
    return spans


def load_candidates(csv_path, wav_path, model, processor, verbose=False, log_every=1):
    """
    Every row in csv_path is (start, stop) sample offsets into wav_path
    bounding one full motif candidate. No NOISE-classification
    filtering is applied within a candidate -- every analysis window in
    [start, stop) is embedded and kept.

    verbose logs progress every log_every candidates -- each candidate
    is a real (multi-second) Whisper forward pass over its own windows,
    so this loop is comparatively slow per item and worth a tighter
    default log interval than decode_all()'s.
    """
    waveform, sr = load_filtered_waveform(wav_path, model.band)
    spans = filtered_spans(csv_path, waveform.shape[1])
    n_rows = len(spans)

    candidates = []
    start_time = time.time() if verbose else None
    for i, (start, stop) in enumerate(spans):
        clip = waveform[:, start:stop]
        results = list(process(clip, model, processor))
        embeddings = np.array([r['embeddings'].detach().cpu().numpy() for r in results])
        embeddings = embeddings.reshape((embeddings.shape[0], embeddings.shape[2]))
        classifications = [classify(r['classifications']) for r in results]
        # region embeddings and the sequence to decode are the same array
        # here -- a candidate already IS the whole unit of interest, with
        # no surrounding file context for the flank states to model.
        candidates.append((embeddings, embeddings, classifications))

        if verbose and ((i + 1) % log_every == 0 or i + 1 == n_rows):
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            eta = (n_rows - (i + 1)) / rate if rate > 0 else float('inf')
            print(f"  embedded {i + 1}/{n_rows} ({(i + 1) / n_rows * 100:.1f}%) "
                  f"elapsed={elapsed:.1f}s rate={rate:.2f}/s eta={eta:.1f}s")

    return candidates


def find_non_noise_spans(classifications, min_size=10):
    """
    (start_frame, stop_frame_exclusive) for each contiguous run of
    classifications != 'NOISE' at least min_size frames long -- same
    segmentation lib_phmm.signals.bounded_regions() uses (verified
    equivalent), just returning frame-index boundaries instead of sliced
    lists, so a caller that also needs e.g. sample offsets (to slice real
    audio for a region, not just its embeddings) doesn't have to re-derive
    positions after the fact.
    """
    spans = []
    start = None
    n = len(classifications)
    for i, c in enumerate(classifications):
        if c != 'NOISE':
            if start is None:
                start = i
        else:
            if start is not None and i - start >= min_size:
                spans.append((start, i))
            start = None
    if start is not None and n - start >= min_size:
        spans.append((start, n))
    return spans


def extract_non_noise_candidates(embeddings, classifications, min_size=10):
    """
    Turn one continuously-embedded file (embed_full_file()'s output) into
    candidate tuples in the same (embeddings, embeddings, classifications)
    shape load_candidates() produces -- one per contiguous non-NOISE run of
    at least min_size frames (find_non_noise_spans()), the same
    segmentation processing.py's motif mode uses (lib_phmm.signals.
    bounded_regions()), so a region here means the same thing it does
    there: a stretch the classifier itself thinks isn't background, with
    no start/stop boundary given by a human.
    """
    spans = find_non_noise_spans(classifications, min_size=min_size)
    return [(embeddings[start:stop], embeddings[start:stop], classifications[start:stop])
            for start, stop in spans]


def load_raw_resampled(wav_path, target_sample_rate):
    """
    Like load_waveform_at(), minus load_filtered_waveform()'s band-pass --
    for writing region audio back out in the same raw, unfiltered shape
    `train` expects its own CSV-bounded wav input in (train applies the
    filter itself at load time; pre-filtering here would double-filter it
    if this output is later fed back into train as a fresh csv_path/
    wav_path pair).
    """
    waveform, sr = torchaudio.load(str(wav_path))
    if waveform.shape[0] > 1:
        waveform = waveform[:1]
    if sr != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, target_sample_rate)
    return waveform


def load_embeddings_cache(embeddings_path):
    """
    (embeddings, classifications, step_samples, sample_rate, class_probs)
    from an embeddings.pkl; class_probs is None for a cache written before
    they were stored (a 4-tuple).
    """
    with open(embeddings_path, "rb") as f:
        cached = pkl.load(f)
    if len(cached) == 4:
        return (*cached, None)
    return cached


def embed_and_cache(wav_path, output_path, embedding_model, verbose=False, target_sample_rate=None):
    """
    Embed one file via embed_full_file(), caching to output_path/
    embeddings.pkl in the (embeddings, classifications, step_samples,
    sample_rate, class_probs) shape find_in_file() and `extend`'s candidate
    extraction both read (see load_embeddings_cache()). Shared so a later `find`/`extend-candidates` pointed at the
    same output_path reuses this instead of re-embedding.
    """
    output_path.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_path / "embeddings.pkl"
    if embeddings_path.exists():
        embeddings, classifications, step_samples, sample_rate, _ = load_embeddings_cache(embeddings_path)
        print(f"Loaded cached embeddings from: {embeddings_path}")
    else:
        model, processor = load_embedding_model(embedding_model)
        embeddings, classifications, step_samples, sample_rate, class_probs = embed_full_file(
            wav_path, model, processor, verbose=verbose,
            target_sample_rate=target_sample_rate)
        with open(embeddings_path, "wb") as f:
            pkl.dump((embeddings, classifications, step_samples, sample_rate, class_probs), f)
    print(f"{len(embeddings)} windows embedded ({step_samples} samples/window hop, {sample_rate} Hz)")
    if sample_rate != CONFIG['sampling_rate']:
        # See find_in_file()'s identical warning -- nothing in this pipeline
        # resamples on its own, so a rate mismatch here silently degrades
        # whatever downstream matching/merging this embedding feeds into.
        print(f"  WARNING: file is {sample_rate} Hz but CONFIG['sampling_rate'] is "
              f"{CONFIG['sampling_rate']} Hz and nothing resamples -- Whisper sees this audio "
              f"scaled by {sample_rate / CONFIG['sampling_rate']:.3g}x. Match quality is only "
              f"meaningful if the training audio had this same rate.")
    return embeddings, classifications, step_samples, sample_rate


def sweep(candidates, max_match=MAX_MATCH, min_match_states=MIN_STATES, flank_dwell_frames=None,
          flank_alpha=500.0, require_full_match=False, construction=None, var_floor=VAR_FLOOR):
    """
    max_match caps how many sub-models sweep_one_state_count() may
    greedily add (BIC then picks how many of those to actually keep).
    Cost is roughly O(max_match * candidates^2) per n_match_states value
    -- see sweep_one_state_count()/filter_candidates_by_medoid()'s
    docstrings -- so raising it much past the default scales the whole
    sweep accordingly, not just this one knob.

    min_match_states raises the floor BIC's n_match_states sweep starts
    from (default MIN_STATES=3). BIC's own parameter penalty
    (count_params()) scales with n_sub_models * n_match_states, so with a
    large n_sub_models pool (e.g. --all-medoids on a big filtered
    candidate set) it will floor n_match_states at whatever the sweep's
    minimum is even when the true motif shape needs more segments to
    represent (see top_k_switchpoints()/make_hmm() -- n_match_states is
    literally the cap on piecewise segments used to compress each
    candidate). Raising this floor is how to force the sweep to only
    consider state counts rich enough to capture that shape.

    require_full_match forwards to decode_all()/phmm.viterbi() for every
    trial decode in the sweep -- see phmm.viterbi()'s docstring. Off by
    default. Passing it through here (not just at find time) means model
    selection itself is scored the way the model will actually be
    decoded, instead of picking a state count/sub-model set under lenient
    partial-match scoring and then deploying it under a stricter rule.

    construction: optional make_hmm() emission settings (members, variance,
    max_members, shrinkage), forwarded to every trial model.
    """
    D = candidates[0][0].shape[1]
    n_frames_total = sum(len(embedding) for embedding, _, _ in candidates)
    nested_results = Parallel(n_jobs=min(MAX_STATES - min_match_states, os.cpu_count()), backend="loky", verbose=10)(
        delayed(sweep_one_state_count)(n_match_states, candidates, max_match, D, n_frames_total,
                                        flank_dwell_frames=flank_dwell_frames, flank_alpha=flank_alpha,
                                        require_full_match=require_full_match, var_floor=var_floor,
                                        **(construction or {}))
        for n_match_states in range(min_match_states, MAX_STATES)
    )
    return [r for sublist in nested_results for r in sublist]


def sweep_all_medoids(candidates, min_match_states=MIN_STATES, flank_dwell_frames=None, flank_alpha=500.0,
                       require_full_match=False, construction=None, var_floor=VAR_FLOOR):
    """
    --all-medoids counterpart to sweep(): every filtered candidate
    becomes a sub-model unconditionally (score_all_as_submodels()), so
    this is one make_hmm()+decode_all() per n_match_states value instead
    of sweep()'s O(max_match * candidates^2) greedy search per value --
    --max-match is unused here. Only n_match_states is still BIC-picked.

    min_match_states: see sweep()'s docstring -- the same BIC-floors-at-
    the-minimum effect applies here too, and is usually more pronounced,
    since --all-medoids' whole point is a large n_sub_models pool (one
    per filtered candidate), which is exactly what inflates
    count_params()'s penalty against raising n_match_states at all.

    require_full_match, construction: see sweep()'s docstring.
    """
    D = candidates[0][0].shape[1]
    n_frames_total = sum(len(embedding) for embedding, _, _ in candidates)
    return Parallel(n_jobs=min(MAX_STATES - min_match_states, os.cpu_count()), backend="loky", verbose=10)(
        delayed(score_all_as_submodels)(n_match_states, candidates, D, n_frames_total,
                                         flank_dwell_frames=flank_dwell_frames, flank_alpha=flank_alpha,
                                         require_full_match=require_full_match, var_floor=var_floor,
                                         **(construction or {}))
        for n_match_states in range(min_match_states, MAX_STATES)
    )


def assign_submodels(paths, n_states):
    """
    For each Viterbi path, the sub-model index (n) most represented
    among its match-state steps (majority vote across the path), or -1
    if the path visited no match state at all (pure N/B/E/C/J -- no
    well-fit candidate should normally hit this, but a badly-fit one
    could).
    """
    assignments = []
    for path in paths:
        counts = {}
        for step in path:
            if step.state < phmm.MATCH_STATE:
                continue
            idx = step.state - phmm.MATCH_STATE
            n = idx // n_states
            counts[n] = counts.get(n, 0) + 1
        assignments.append(max(counts, key=counts.get) if counts else -1)
    return assignments


def write_submodel_audio(wav_path, spans, submodel_ids, n_models, output_path, suffix="",
                          gap_seconds=0.0, target_sample_rate=None, band=None):
    """
    One submodel_<n><suffix>.wav per sub-model id: the raw audio of
    every (span, submodel_id) pair assigned to it, concatenated back to
    back in span order. Used for both training's whole-candidate spans
    (assign_submodels()) and search's motif-hit spans
    (extract_motif_segments()) -- same shape either way: a list of
    (start, stop) sample spans and a parallel list of submodel ids.
    Re-loads/filters the source wav rather than reusing an
    already-loaded one, since the caller's embeddings may have come
    from a pkl cache this run.

    gap_seconds > 0 inserts that much digital silence between
    consecutive clips (none before the first or after the last) so
    where one hit ends and the next begins is audible/visible in a
    waveform view, instead of every occurrence running seamlessly into
    the next. Default 0.0 keeps clips back to back, unchanged.

    target_sample_rate MUST match whatever the caller's spans were
    computed in (find resamples to the model's training rate before
    embedding, so its spans are in that domain) -- reloading at the
    source rate here would slice at offsets scaled by the rate ratio and
    export the wrong audio.
    """
    waveform, sr = load_waveform_at(wav_path, target_sample_rate, band)
    n_samples = waveform.shape[1]
    gap_samples = int(round(gap_seconds * sr))
    gap = torch.zeros((waveform.shape[0], gap_samples)) if gap_samples > 0 else None
    for n in range(n_models):
        idxs = [i for i, sid in enumerate(submodel_ids) if sid == n]
        if not idxs:
            print(f"  submodel {n}: nothing assigned, skipping audio export")
            continue
        clips = [waveform[:, spans[i][0]:min(spans[i][1], n_samples)] for i in idxs]
        if gap is not None:
            interleaved = [clips[0]]
            for clip in clips[1:]:
                interleaved.append(gap)
                interleaved.append(clip)
            clips = interleaved
        concatenated = torch.cat(clips, dim=1)
        out_file = output_path / f"submodel_{n}{suffix}.wav"
        torchaudio.save(str(out_file), concatenated, sr)
        print(f"  submodel {n}: {len(idxs)} -> {out_file}")

    n_unassigned = sum(1 for sid in submodel_ids if sid == -1)
    if n_unassigned:
        print(f"  {n_unassigned} had no match-state visits (submodel_id=-1), excluded from audio export")


TRAINING_METADATA_NAME = "training_metadata.json"
# Written next to extend-candidates' output / train-candidates' model:
# Every non-NOISE region extend-candidates found, with its candidate index
# when long enough to join the pool ("baked" stem for the baked pool), and
# the candidate indices train-candidates' DTW filter kept as medoids.
CANDIDATE_SOURCES_NAME = "candidate_sources.csv"
CANDIDATE_MEDOIDS_NAME = "candidate_medoids.csv"


def training_metadata_path(model_path):
    """Sidecar sitting next to a model pickle, written by `train`."""
    return Path(model_path).parent / TRAINING_METADATA_NAME


def save_training_metadata(output_path, sample_rate, wav_path, embedding_model):
    """
    Record what `train` actually ran on, next to the model it produced.

    The sample rate is the load-bearing part: nothing in this pipeline
    resamples on its own, and process() hands raw native-rate samples to
    the Whisper feature extractor while declaring CONFIG['sampling_rate'],
    so the model only ever sees audio the way its training data sounded.
    Searching a recording at a different rate silently shifts it in
    pitch/time relative to everything the model learned. Persisting the
    rate here lets find resample to match instead of hardcoding it.

    embedding_model (an EMBEDDING_MODELS key) is the model the training
    candidates were embedded with -- find has to embed search audio with
    the same one, or the HMM's emissions live in a different space.
    """
    meta = {
        "sample_rate": int(sample_rate),
        "embedding_model": embedding_model,
        "trained_from": str(wav_path),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    path = Path(output_path) / TRAINING_METADATA_NAME
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote training metadata ({sample_rate} Hz, {embedding_model}) to: {path}")


def load_training_embedding_model(model_path):
    """
    The embedding model the model at model_path was trained on, from its
    sidecar -- DEFAULT_EMBEDDING_MODEL (whisper) for models written before
    this was recorded, which all used it.
    """
    path = training_metadata_path(model_path)
    if not path.exists():
        return DEFAULT_EMBEDDING_MODEL
    with open(path) as f:
        return json.load(f).get("embedding_model", DEFAULT_EMBEDDING_MODEL)


def load_training_sample_rate(model_path):
    """
    The rate the model at model_path was trained at, or None if the sidecar
    is missing (models produced before it existed). None means "don't
    resample" -- the old behaviour, which is right only when the search
    audio already happens to match the training rate.
    """
    path = training_metadata_path(model_path)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return int(json.load(f)["sample_rate"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        print(f"WARNING: could not read {path} ({e}) -- not resampling")
        return None


def load_waveform_at(wav_path, target_sample_rate=None, band=None):
    """
    load_filtered_waveform() plus an optional resample to
    target_sample_rate, returning (waveform, effective_sample_rate).

    Every consumer of a waveform in `find` goes through this so the
    embeddings, the frame->sample arithmetic, and the exported hit audio
    all live in one consistent sample-rate domain. Resampling after the
    band-pass is fine: the filter's corners are specified in Hz and were
    applied correctly at the source rate.
    """
    waveform, sr = load_filtered_waveform(wav_path, band)
    if target_sample_rate is not None and sr != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, target_sample_rate)
        sr = target_sample_rate
    return waveform, sr


def embed_full_file(wav_path, model, processor, verbose=False, log_every=None, target_sample_rate=None):
    """
    Embed an entire (potentially long) recording via the same sliding
    window as load_candidates(), but continuously across the whole file
    instead of per-candidate slices -- for `find`, not `train`. Returns
    (embeddings, classifications, step_samples, sample_rate, class_probs):
    an (n_windows, D) array, a parallel list of per-window
    BURST/ECHO/UP/DOWN/NOISE labels (see lib_phmm.signals.classify()/
    LABEL_MAP), the sample hop between windows (needed to convert frame
    indices in a Viterbi path back to sample offsets), the sample rate
    those offsets are in, and the classifier's (n_windows, n_classes)
    softmax in LABEL_MAP order that the labels are the argmax of (what
    lib_phmm.viterbi_smoothing decodes).

    sample_rate is the file's own rate, or target_sample_rate when
    resampling to it (see load_waveform_at()). It is NOT
    CONFIG['sampling_rate']: converting offsets to seconds with that (as
    this used to) reports times scaled by actual_rate/16000 -- e.g. 3x too
    long for a 48kHz recording.

    model.forward() already computes both outputs from the same pass
    over each window (see WDPWhisperEmbModelV2.forward() in
    lib_phmm/model.py) -- classifications used to be dropped on the
    floor here, so re-deriving them for an already-embedded recording
    meant re-running the model over its audio all over again. Capturing
    them alongside embeddings on this same pass costs nothing extra.
    """
    waveform, sr = load_waveform_at(wav_path, target_sample_rate, model.band)
    step_samples = CONFIG['window_size_samples'] // CONFIG['step_denominator']
    n_expected = -(-waveform.shape[1] // step_samples)  # ceil division

    if verbose and log_every is None:
        log_every = max(1, n_expected // 20)

    raw_embeddings = []
    class_probs = []
    start_time = time.time() if verbose else None
    for i, result in enumerate(process(waveform, model, processor)):
        raw_embeddings.append(result['embeddings'].detach().cpu().numpy())
        class_probs.append(class_probabilities(result['classifications']))
        if verbose and ((i + 1) % log_every == 0 or i + 1 == n_expected):
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            eta = (n_expected - (i + 1)) / rate if rate > 0 else float('inf')
            print(f"  embedded {i + 1}/{n_expected} windows ({(i + 1) / n_expected * 100:.1f}%) "
                  f"elapsed={elapsed:.1f}s rate={rate:.2f}/s eta={eta:.1f}s")

    embeddings = np.array(raw_embeddings)
    embeddings = embeddings.reshape((embeddings.shape[0], embeddings.shape[2]))
    class_probs = np.array(class_probs)
    classifications = [LABEL_MAP[int(i)] for i in class_probs.argmax(axis=1)]
    return embeddings, classifications, step_samples, sr, class_probs


WHISTLE_LABEL = 'WHISTLE'


def extract_motif_segments(path, hmm, n_states, embeddings, noise_pdf=None, classifications=None):
    """
    Walk a Viterbi path and return (start_frame, stop_frame, submodel,
    mean_score, mean_noise_score, mean_llr_score, majority_class,
    majority_fraction, whistle_direction) for each contiguous B..E domain
    -- one entry per detected motif occurrence. Frame indices are into
    the decoded embedding sequence; multiply by embed_full_file()'s
    step_samples to get sample offsets.

    mean_score is the mean per-frame emission log2-likelihood
    (hmm.pdf[n][k].ll(embeddings[time]), same conversion viterbi() uses
    internally) over the segment's matched frames -- a match-quality
    signal that's independent of apply_search_transitions()'s ec/ej/jj/jb
    overrides, so it's useful for filtering false positives that the
    loop-back bias let through on transition-prior cheapness alone
    rather than genuine acoustic similarity.

    mean_noise_score/mean_llr_score are only populated when noise_pdf is
    given (the --noise-wav mixture model, see build_noise_model()) --
    None otherwise. mean_noise_score is the same matched frames' mean
    log2-likelihood under noise_pdf instead of the match states.
    mean_llr_score is mean_score - mean_noise_score: since both are
    log2-likelihoods, their difference is the log2 likelihood ratio
    motif-vs-noise (log(P_match/P_noise), base 2) -- positive means the
    segment fits the motif model better than background even after
    accounting for how plausible that stretch of audio is as noise,
    which mean_score alone can't tell you (a low mean_score can still
    beat an even-lower-likelihood noise stretch, or a high mean_score
    can be unremarkable if that region is generically easy to score high
    under noise too).

    majority_class/majority_fraction/whistle_direction are only populated
    when classifications is given (embed_full_file()'s per-window
    BURST/ECHO/UP/DOWN/NOISE labels, aligned frame-for-frame with
    embeddings) -- None otherwise. UP and DOWN are pooled into a single
    WHISTLE label for the vote: a real whistle sweeps, so its frames
    legitimately split between UP and DOWN, and voting on the raw labels
    lets that split cost the segment its majority (e.g. 45% UP/40% DOWN/
    15% NOISE would report "UP" at only 0.45 confidence, when ~85% of the
    segment is actually whistle of some direction). majority_class is the
    most common pooled label (BURST/ECHO/WHISTLE/NOISE) among the
    segment's matched frames (collections.Counter over
    classifications[step.time] for each matched frame); majority_fraction
    is that count divided by the segment's frame count, i.e. how
    internally consistent the segment's classification is (1.0 = every
    frame agreed). whistle_direction (UP/DOWN/mixed, else None) is only
    set when majority_class is WHISTLE -- whichever of the raw UP/DOWN
    counts was larger, or "mixed" on an exact tie -- so the pooling above
    doesn't lose direction entirely.

    Segment-tracking logic adapted from
    lib_phmm.visualization.extract_match_wav, stripped of the
    audio-reconstruction machinery that function also does for
    plotting -- not needed here, this only wants the spans (+ scores).
    """
    segments = []
    seg_start, seg_stop, seg_model, seg_scores, seg_noise_scores, seg_classes = None, None, None, [], [], []
    for step in path:
        if step.state == phmm.B:
            seg_start, seg_stop, seg_model, seg_scores, seg_noise_scores, seg_classes = None, None, None, [], [], []
        elif step.state == phmm.E:
            if seg_start is not None:
                mean_score = sum(seg_scores) / len(seg_scores)
                if noise_pdf is not None:
                    mean_noise_score = sum(seg_noise_scores) / len(seg_noise_scores)
                    mean_llr_score = mean_score - mean_noise_score
                else:
                    mean_noise_score, mean_llr_score = None, None
                if classifications is not None:
                    pooled = [WHISTLE_LABEL if c in ('UP', 'DOWN') else c for c in seg_classes]
                    label, count = Counter(pooled).most_common(1)[0]
                    majority_class, majority_fraction = label, count / len(seg_classes)
                    if majority_class == WHISTLE_LABEL:
                        n_up = sum(1 for c in seg_classes if c == 'UP')
                        n_down = sum(1 for c in seg_classes if c == 'DOWN')
                        if n_up > n_down:
                            whistle_direction = 'UP'
                        elif n_down > n_up:
                            whistle_direction = 'DOWN'
                        else:
                            whistle_direction = 'mixed'
                    else:
                        whistle_direction = None
                else:
                    majority_class, majority_fraction, whistle_direction = None, None, None
                segments.append((seg_start, seg_stop, seg_model, mean_score, mean_noise_score, mean_llr_score,
                                  majority_class, majority_fraction, whistle_direction))
            seg_start, seg_stop, seg_model, seg_scores, seg_noise_scores, seg_classes = None, None, None, [], [], []
        elif step.state >= phmm.MATCH_STATE:
            idx = step.state - phmm.MATCH_STATE
            n, k = idx // n_states, idx % n_states
            if seg_start is None:
                seg_start = step.time
                seg_model = n
            seg_stop = step.time
            seg_scores.append(hmm.pdf[n][k].ll(embeddings[step.time]) / math.log(2.0))
            if noise_pdf is not None:
                seg_noise_scores.append(noise_pdf.ll(embeddings[step.time]) / math.log(2.0))
            if classifications is not None:
                seg_classes.append(classifications[step.time])
    return segments


def fit_model_from_candidates(candidates, args):
    """
    DTW-filter + BIC-sweep discovery path shared by `train` (its "no
    cached model" branch) and `train-candidates` (always runs this):
    dtw_filter_candidates() then fit_filtered_candidates().

    Returns (hmm, n_states, n_models, best, flank_dwell_frames, n_filtered).
    Reads dtw_warping_band/dtw_epochs/dtw_restarts/dtw_density_tolerance/dtw_norm/dtw_zscore/
    dtw_max_candidates/dtw_seed/dtw_rel_band/dtw_length_penalty/
    all_medoids/max_match/min_match_states/flank_dwell_frames/flank_alpha/
    require_full_match/variance/max_members/shrinkage/var_floor off of args --
    train_parser and train_candidates_parser both define all of these with
    the same names.

    variance != 'medoid' also keeps each medoid's leaf cluster and builds
    the sub-models from all of its members (see make_hmm()).
    """
    if args.min_match_states >= MAX_STATES:
        raise ValueError(f"--min-match-states ({args.min_match_states}) must be less than "
                          f"MAX_STATES ({MAX_STATES}), or the sweep has no state counts left to try")
    filtered, construction, medoid_ids = dtw_filter_candidates(candidates, args)
    hmm, n_states, n_models, best, flank_dwell_frames = fit_filtered_candidates(
        candidates, filtered, construction, medoid_ids, args)
    return hmm, n_states, n_models, best, flank_dwell_frames, len(filtered)


def dtw_filter_candidates(candidates, args):
    """
    The DTW hierarchical k-medoid filter of fit_model_from_candidates():
    (filtered medoids, construction for make_hmm() or None, medoid candidate
    indices). Split out so one filter result can be fit several ways (its
    k-medoids seed is std::random_device, so a rerun picks other medoids).
    """
    print("==========================================")
    print("DTW hierarchical k-medoid filtering        ")
    print("==========================================")
    pooled = args.variance != 'medoid'
    filtered = filter_candidates_by_medoid(
        candidates,
        warping_band=args.dtw_warping_band,
        epochs=args.dtw_epochs,
        restarts=args.dtw_restarts,
        tolerance=args.dtw_density_tolerance,
        norm=args.dtw_norm,
        zscore=args.dtw_zscore,
        return_members=pooled,
        return_ids=True,
        max_candidates=args.dtw_max_candidates or None,
        seed=args.dtw_seed,
        rel_band=args.dtw_rel_band,
        length_penalty=args.dtw_length_penalty,
    )
    construction = None
    medoid_ids = filtered[-1]
    if pooled:
        filtered, members = filtered[0], filtered[1]
        sizes = np.array([1 + len(m) for m in members])
        # only the max_members nearest are ever read -- don't ship the whole
        # candidate pool to every sweep worker
        members, args.max_members = cap_members(members, args.variance, args.max_members)
        construction = dict(members=members, variance=args.variance,
                            max_members=args.max_members, shrinkage=args.shrinkage)
        print(f"sub-model construction: variance={args.variance} from all cluster members "
              f"(cluster size median {np.median(sizes):.0f}, max {sizes.max()}; "
              f"max_members={args.max_members}, shrinkage={args.shrinkage})")
    else:
        filtered = filtered[0]
    print(f"DTW medoid filter: {len(candidates)} candidates -> {len(filtered)} medoids "
          f"(restarts={args.dtw_restarts}, tolerance={args.dtw_density_tolerance}, "
          f"norm={args.dtw_norm}, zscore={args.dtw_zscore}, rel_band={args.dtw_rel_band}, "
          f"length_penalty={args.dtw_length_penalty})")
    return filtered, construction, medoid_ids


def fit_filtered_candidates(candidates, filtered, construction, medoid_ids, args):
    """
    The BIC sweep + make_hmm() of fit_model_from_candidates() on a
    dtw_filter_candidates() result. Returns (hmm, n_states, n_models, best,
    flank_dwell_frames).
    """
    lengths = [len(embedding) for embedding, _, _ in candidates]
    mean_len, median_len, max_len = float(np.mean(lengths)), float(np.median(lengths)), int(np.max(lengths))
    print(f"candidate lengths (frames): mean={mean_len:.1f} median={median_len:.1f} max={max_len}")

    flank_dwell_frames = args.flank_dwell_frames if args.flank_dwell_frames is not None else mean_len
    print(f"flank dwell target: {flank_dwell_frames:.1f} frames (flank_alpha={args.flank_alpha})")

    n_filtered = len(filtered)
    print("==========================================")
    print("Parameter sweep HMM                        ")
    print("==========================================")
    print(f"n_match_states sweep floor: {args.min_match_states} (default {MIN_STATES}) -- "
          f"BIC picks the best of [{args.min_match_states}, {MAX_STATES}); var_floor={args.var_floor}")
    if args.all_medoids:
        print(f"all_medoids: every one of {n_filtered} filtered candidates becomes a sub-model (--max-match ignored)")
        results = sweep_all_medoids(filtered, min_match_states=args.min_match_states,
                                     flank_dwell_frames=flank_dwell_frames, flank_alpha=args.flank_alpha,
                                     require_full_match=args.require_full_match, construction=construction,
                                     var_floor=args.var_floor)
    else:
        print(f"max_match={args.max_match} (cost scales ~O(max_match * candidates^2) per n_match_states value)")
        results = sweep(filtered, max_match=args.max_match, min_match_states=args.min_match_states,
                         flank_dwell_frames=flank_dwell_frames, flank_alpha=args.flank_alpha,
                         require_full_match=args.require_full_match, construction=construction,
                         var_floor=args.var_floor)
    best = min(results, key=lambda r: r["bic"])
    best["medoid_ids"] = medoid_ids  # for train-candidates' candidate_medoids.csv
    hmm, n_states = make_hmm(best["exemplar_embeddings"], best["exemplar_classifications"], best["n_match_states"],
                              flank_dwell_frames=flank_dwell_frames, flank_alpha=args.flank_alpha,
                              members=best["exemplar_members"], variance=args.variance,
                              max_members=args.max_members, shrinkage=args.shrinkage,
                              var_floor=args.var_floor)
    n_models = len(hmm.pdf)
    print(f"selected n_match_states={best['n_match_states']}, n_sub_models={best['n_sub_models']}, BIC={best['bic']:.1f}")

    return hmm, n_states, n_models, best, flank_dwell_frames


def score_candidates(candidates, hmm, n_states, n_models, best, n_filtered, output_path, args, dt):
    """
    decode_all() the full candidate pool against a fitted/loaded model and
    write metrics.csv -- shared by `train` (both its cached-model and
    freshly-fit branches) and `train-candidates`.

    Returns (scores_norm, paths, well_fits).
    """
    print("==========================================")
    print("Scoring against the full candidate pool    ")
    print("==========================================")
    scores_norm, paths, raw_scores = decode_all(candidates, hmm, verbose=args.verbose,
                                                 require_full_match=args.require_full_match)
    well_fits, well_fits_scores = best_fit(scores_norm, args.well_fit_threshold)
    total_fit = sum(scores_norm)

    msa = build_msa_from_paths(candidates, paths, n_models, n_states)
    metrics = compute_all_metrics(msa, len(candidates))
    metrics_df = metrics_to_dataframe(metrics)
    metrics_df.insert(0, 'run', dt)
    metrics_df.insert(1, 'n_candidates_total', len(candidates))
    metrics_df.insert(2, 'n_candidates_filtered', n_filtered)
    metrics_df.insert(3, 'n_match_states', best['n_match_states'])
    metrics_df.insert(4, 'n_sub_models', best['n_sub_models'])
    metrics_df.insert(5, 'bic', best['bic'])
    metrics_df.insert(6, 'mean_fit', total_fit / len(candidates))
    metrics_df.insert(7, 'well_fit_count', len(well_fits))
    metrics_df.insert(8, 'well_fit_rate', len(well_fits) / len(candidates) * 100)
    metrics_df.to_csv(output_path / "metrics.csv", index=False)
    print(metrics_df.to_string(index=False))

    return scores_norm, paths, well_fits


def run_train(args):
    dt = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    model_name = args.model_name or f"phmm_{Path(args.wav_path).stem.lower()}.pkl"
    model_path = output_path / model_name
    model_was_cached = model_path.exists()

    # Written up front (not after the sweep) so it lands even when the model
    # itself is loaded from cache below -- find needs it either way.
    with wave.open(str(args.wav_path), 'rb') as _w:
        training_sample_rate = _w.getframerate()
    save_training_metadata(output_path, training_sample_rate, args.wav_path, args.embedding_model)

    print("==========================================")
    print("Motif discovery: embedding candidates       ")
    print("==========================================")
    candidates_path = output_path / "candidates.pkl"
    if candidates_path.exists():
        with open(candidates_path, "rb") as f:
            candidates = pkl.load(f)
        print(f"Loaded cached candidate embeddings from: {candidates_path}")
    else:
        model, processor = load_embedding_model(args.embedding_model)
        candidates = load_candidates(args.csv_path, args.wav_path, model, processor, verbose=args.verbose)
        with open(candidates_path, "wb") as f:
            pkl.dump(candidates, f)
    print(f"{len(candidates)} candidates embedded")

    # spans are derived from csv_path/wav_path rather than cached in
    # candidates.pkl -- they're fully determined by the two, so this stays
    # correct on a cache hit without widening what gets pickled there.
    spans = filtered_spans(args.csv_path, wav_num_samples(args.wav_path))
    assert len(spans) == len(candidates), (
        f"spans ({len(spans)}) don't match cached candidates ({len(candidates)}) -- "
        f"csv_path/wav_path must have changed since candidates.pkl was written; "
        f"delete {candidates_path} and rerun"
    )

    if model_was_cached:
        print("==========================================")
        print("Model already exists -- loading, not recomputing")
        print("==========================================")
        with open(model_path, "rb") as f:
            model_record = pkl.load(f)
        hmm      = model_record["hmm"]
        n_states = model_record["n_states"]
        n_models = model_record["n_models"]
        best = {
            "n_match_states": model_record["n_match_states"],
            "n_sub_models": model_record["n_sub_models"],
            "bic": model_record["bic"],
        }
        n_filtered = model_record.get("n_candidates_filtered")
        flank_dwell_frames = model_record.get("flank_dwell_frames")
        print(f"Loaded model from: {model_path} "
              f"(n_match_states={best['n_match_states']}, n_sub_models={best['n_sub_models']}, BIC={best['bic']:.1f})")
    else:
        hmm, n_states, n_models, best, flank_dwell_frames, n_filtered = fit_model_from_candidates(candidates, args)

    scores_norm, paths, well_fits = score_candidates(candidates, hmm, n_states, n_models, best, n_filtered,
                                                      output_path, args, dt)

    print("==========================================")
    print("Sub-model assignments                      ")
    print("==========================================")
    submodel_ids = assign_submodels(paths, n_states)
    assignments_df = pd.DataFrame({
        "candidate_id": range(len(candidates)),
        "start": [s for s, _ in spans],
        "stop": [e for _, e in spans],
        "submodel_id": submodel_ids,
        "score_norm": scores_norm,
    })
    assignments_path = output_path / "submodel_assignments.csv"
    assignments_df.to_csv(assignments_path, index=False)
    print(f"Saved sub-model assignments to {assignments_path}")

    print("==========================================")
    print("Sub-model audio export                     ")
    print("==========================================")
    write_submodel_audio(args.wav_path, spans, submodel_ids, n_models, output_path,
                         band=embedding_band(args.embedding_model))

    if not model_was_cached:
        model_record = {
            "hmm": hmm,
            "n_states": n_states,
            "n_models": n_models,
            "n_match_states": best["n_match_states"],
            "n_sub_models": best["n_sub_models"],
            "bic": best["bic"],
            "csv_path": str(args.csv_path),
            "wav_path": str(args.wav_path),
            "n_candidates_total": len(candidates),
            "n_candidates_filtered": n_filtered,
            "max_match": args.max_match,
            "all_medoids": args.all_medoids,
            "variance": args.variance,
            "flank_dwell_frames": flank_dwell_frames,
            "flank_alpha": args.flank_alpha,
            "var_floor": args.var_floor,
            "run": dt,
        }
        with open(model_path, "wb") as f:
            pkl.dump(model_record, f)
        print(f"Saved model to {model_path}")
    else:
        print(f"Model at {model_path} was loaded from cache, not re-saved")

    print("==========================================")
    print("Done")
    print("==========================================")


def apply_search_transitions(hmm, repeat_prob, gap_dwell_frames):
    """
    Mutate a loaded model's flank transitions in place for `find`'s
    "many occurrences in one long file" decode -- both overrides are
    read-write pybind11 fields, no retraining needed.

    `ec`/`ej` (E -> C "done, background forever" vs E -> J "loop back,
    keep scanning for another occurrence") were estimated from training
    candidates, each of which contains exactly one motif occurrence by
    construction -- estimate_transitions() only ever observes the "one
    motif then exit" event (ec_hits_total += 1, unconditionally, once
    per exemplar) and never an ej event, so ec comes out of training
    near 1 regardless of the data. C has no transition back out of it
    in this topology, so left as trained, Viterbi would exit to C after
    the *first* hit here and silently absorb every later occurrence
    into one long C run instead of finding it.

    jj/jb (J's own self-transition -- how long the model tolerates
    dwelling in J, i.e. background *between* two motif occurrences,
    before giving up and trying B anyway) are hardcoded constants in
    phmm_utils.py (DEFAULT_JJ=0.01), never estimated from data -- mean
    dwell ~1 frame. That's fine once ej routes the path into J at all,
    but the "memory" of having just exited a match decays almost
    immediately (~6.6 bits/frame), so any real gap of more than a
    couple of frames between occurrences already loses the next hit
    before it starts. gap_dwell_frames sizes a gap tolerance for this
    search, same dwell_to_prior_mean() math train's --flank-dwell-frames
    uses for N/C.
    """
    hmm.trans.ej = math.log2(repeat_prob)
    hmm.trans.ec = math.log2(1.0 - repeat_prob)
    jj = dwell_to_prior_mean(gap_dwell_frames)
    hmm.trans.jj = math.log2(jj)
    hmm.trans.jb = math.log2(1.0 - jj)


def build_noise_model(noise_wav_path, output_path, embedding_model, n_components=None, bayesian=False,
                       var_floor=0.1, var_scale=1.0, verbose=False, seed=None,
                       target_sample_rate=None):
    """
    Ad-hoc "background" emission model for find --noise-wav: a
    MixtureModel fit to the whole file's embeddings. Find-only, never
    touches train/processing.py or the saved model -- see viterbi()'s
    optional noise_pdf argument (profile_hmm.hpp) for why giving N/J/C a
    real emission model helps: without it they're silent/transition-only,
    so a frame only has to be cheaper than the transition cost to get
    pulled into a match run, with no competing "this looks like
    background" hypothesis scored against the same data.

    n_components=None (default): single Gaussian, no EM -- mean/var
    computed directly, weight 1 (log_weight=0.0). This is exactly a
    1-component MixtureModel, verified to score identically to a bare
    Gaussian.

    n_components=k, bayesian=False (default when k given):
    sklearn.mixture.GaussianMixture(n_components=k, covariance_type='diag',
    init_params='k-means++') -- exactly k components.

    n_components=k, bayesian=True: sklearn.mixture.BayesianGaussianMixture
    with k as an upper bound, not a target -- its Dirichlet process
    weight-concentration prior drives unneeded components' weights
    toward ~0 on its own (verified: capping at 6 on 2 true clusters left
    4 components at ~0 weight), so you don't have to search for the
    right k yourself. Components whose weight is ~0 (<1e-3) are dropped
    entirely rather than kept as dead weight in the mixture.

    Both GaussianMixture and BayesianGaussianMixture expose the same
    post-fit shape (means_/covariances_/weights_), so both paths share
    the same extraction code below. sklearn's weights_ are raw
    probabilities either way, not log -- MixtureModel expects
    log_weights, so these get np.log()'d before construction.

    var_floor (matches compress()'s default in lib_phmm/compression.py)
    guards against a near-zero-variance dimension blowing up
    Gaussian.ll()'s division, for every path.

    var_scale > 1.0 inflates every fitted covariance (after the floor is
    applied) by this factor -- a cheap knob for "the noise pdf is too
    narrow, real background keeps out-scoring it as motif" without
    needing to collect more/broader noise recordings. Widening the
    Gaussians raises the noise pdf's likelihood over a larger region of
    embedding space, so more background frames score competitively
    against match states in viterbi(). Trade-off: too high starts
    swallowing real motif frames into background too. Default 1.0 keeps
    today's fit untouched.
    """
    output_path.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_path / "noise_embeddings.pkl"
    if embeddings_path.exists():
        with open(embeddings_path, "rb") as f:
            embeddings, _ = pkl.load(f)
        print(f"Loaded cached noise embeddings from: {embeddings_path}")
    else:
        model, processor = load_embedding_model(embedding_model)
        # noise model only fits a Gaussian/GMM over embeddings -- per-window
        # classifications aren't needed here (unlike find_in_file's
        # embeddings.pkl), so they're computed (free, same forward pass)
        # but not cached.
        # Same target rate as the search audio: the noise model is one side
        # of a likelihood ratio against the match states, so it has to be
        # fit in the same domain or the comparison is meaningless.
        embeddings, _, step_samples, _, _ = embed_full_file(noise_wav_path, model, processor,
                                                          verbose=verbose,
                                                          target_sample_rate=target_sample_rate)
        with open(embeddings_path, "wb") as f:
            pkl.dump((embeddings, step_samples), f)
    print(f"Noise model fit from {len(embeddings)} windows of {noise_wav_path}")

    if n_components is None:
        mean = embeddings.mean(axis=0)
        var = np.maximum(embeddings.var(axis=0), var_floor) * var_scale
        scale_note = f", var_scale={var_scale}" if var_scale != 1.0 else ""
        print(f"Noise model: single Gaussian (no EM){scale_note}")
        return phmm.MixtureModel([phmm.Gaussian(mean, var)], [0.0])

    if bayesian:
        gmm = BayesianGaussianMixture(n_components=n_components, covariance_type='diag',
                                       init_params='k-means++',
                                       weight_concentration_prior_type='dirichlet_process',
                                       random_state=seed)
    else:
        gmm = GaussianMixture(n_components=n_components, covariance_type='diag',
                               init_params='k-means++', random_state=seed)
    gmm.fit(embeddings)

    active = gmm.weights_ > 1e-3
    components = [
        phmm.Gaussian(gmm.means_[i], np.maximum(gmm.covariances_[i], var_floor) * var_scale)
        for i in range(n_components) if active[i]
    ]
    log_weights = np.log(gmm.weights_[active]).tolist()  # weights_ are raw probabilities, not log
    kind = f"Bayesian GMM (Dirichlet process, cap k={n_components})" if bayesian else f"GMM (exactly k={n_components})"
    scale_note = f", var_scale={var_scale}" if var_scale != 1.0 else ""
    print(f"Noise model: {kind}, diag covariance, k-means++ init{scale_note}, "
          f"{active.sum()}/{n_components} active components, weights={[f'{w:.3f}' for w in gmm.weights_[active]]}")
    return phmm.MixtureModel(components, log_weights)


def find_in_file(wav_path, output_path, hmm, n_states, n_models, embedding_model, noise_pdf=None, verbose=False,
                  hit_gap_seconds=0.5, target_sample_rate=None, require_full_match=False):
    """
    Search one recording for hmm's motifs: embed it (cached to
    embeddings.pkl under output_path), Viterbi-decode in one pass, and
    write motif_hits.csv + submodel_<n>_hits.wav under output_path,
    clearing any submodel_*_hits.wav left there from a prior run first.
    Returns the segments found (see extract_motif_segments()).

    require_full_match forwards straight to phmm.viterbi() -- see its
    docstring/profile_hmm.hpp's viterbi() comment. Off by default: a
    match may enter or exit a submodel's state chain at any interior
    state (a partial match). On, a match must run the complete chain,
    true start to true end.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    print("==========================================")
    print("Motif search: embedding target file        ")
    print("==========================================")
    embeddings, classifications, step_samples, sample_rate = embed_and_cache(
        wav_path, output_path, embedding_model, verbose=verbose, target_sample_rate=target_sample_rate)

    print("==========================================")
    print("Motif search: decoding                     ")
    print("==========================================")
    score, path = phmm.viterbi(embeddings, hmm, noise_pdf, require_full_match)
    print(f"Viterbi score: {score:.1f}")

    segments = extract_motif_segments(path, hmm, n_states, embeddings, noise_pdf=noise_pdf,
                                       classifications=classifications)
    print(f"Found {len(segments)} motif occurrences")

    hit_spans = [(start * step_samples, (stop + 1) * step_samples) for start, stop, _, _, _, _, _, _, _ in segments]
    hit_submodel_ids = [model for _, _, model, _, _, _, _, _, _ in segments]
    hit_scores = [score for _, _, _, score, _, _, _, _, _ in segments]
    hit_noise_scores = [noise_score for _, _, _, _, noise_score, _, _, _, _ in segments]
    hit_llr_scores = [llr_score for _, _, _, _, _, llr_score, _, _, _ in segments]
    hit_classes = [cls for _, _, _, _, _, _, cls, _, _ in segments]
    hit_class_confidences = [conf for _, _, _, _, _, _, _, conf, _ in segments]
    hit_whistle_directions = [wd for _, _, _, _, _, _, _, _, wd in segments]

    print("==========================================")
    print("Motif search: writing hits                 ")
    print("==========================================")
    hits_df = pd.DataFrame({
        "hit_id": range(len(segments)),
        "submodel_id": hit_submodel_ids,
        "start_sample": [s for s, _ in hit_spans],
        "stop_sample": [e for _, e in hit_spans],
        # sample_rate is the file's real rate, NOT CONFIG['sampling_rate'] --
        # nothing resamples, so spans are in native samples (see
        # embed_full_file()).
        "start_time_s": [s / sample_rate for s, _ in hit_spans],
        "stop_time_s": [e / sample_rate for _, e in hit_spans],
        "n_frames": [stop - start + 1 for start, stop, _, _, _, _, _, _, _ in segments],
        "mean_emission_score": hit_scores,
        "mean_noise_score": hit_noise_scores,
        "mean_llr_score": hit_llr_scores,
        "classification": hit_classes,
        "classification_confidence": hit_class_confidences,
        "whistle_direction": hit_whistle_directions,
    })
    hits_path = output_path / "motif_hits.csv"
    hits_df.to_csv(hits_path, index=False)
    print(f"Saved {len(segments)} hits to {hits_path}")

    print("==========================================")
    print("Motif search: per-submodel hit audio       ")
    print("==========================================")
    # Clear any submodel_<n>_hits.wav left from a prior run in this same
    # output_path before writing this run's clips -- e.g. re-running find
    # against cached embeddings.pkl with a different --noise-var-scale
    # would otherwise mix stale and fresh clips under the same names/ids
    # with no way to tell them apart. This run's clips are kept (not
    # deleted after writing).
    stale_hit_wavs = sorted(output_path.glob("submodel_*_hits.wav"))
    for f in stale_hit_wavs:
        f.unlink()
    if stale_hit_wavs:
        print(f"  cleared {len(stale_hit_wavs)} submodel_*_hits.wav file(s) from a prior run")
    if segments:
        write_submodel_audio(wav_path, hit_spans, hit_submodel_ids, n_models, output_path,
                              suffix="_hits", gap_seconds=hit_gap_seconds,
                              target_sample_rate=sample_rate, band=embedding_band(embedding_model))
    else:
        print("  no hits, nothing to export")

    return segments


def run_find(args):
    print("==========================================")
    print("Motif search: loading model                ")
    print("==========================================")
    with open(args.model_path, "rb") as f:
        model_record = pkl.load(f)
    hmm      = model_record["hmm"]
    n_states = model_record["n_states"]
    n_models = model_record["n_models"]
    print(f"Loaded model from {args.model_path} "
          f"(n_match_states={model_record['n_match_states']}, n_sub_models={model_record['n_sub_models']})")

    apply_search_transitions(hmm, args.repeat_prob, args.gap_dwell_frames)
    # the noise model gets the floor the motif states were trained with
    var_floor = args.var_floor if args.var_floor is not None else model_record.get("var_floor", VAR_FLOOR)

    # Resample search + noise audio to whatever rate this model was trained
    # at, recorded by `train` next to the model. Nothing else resamples, so
    # a rate mismatch here silently shifts every recording in pitch/time
    # relative to the model's training data. None (no sidecar, e.g. a model
    # from before this existed) keeps the old no-resample behaviour.
    target_sample_rate = args.resample_hz or load_training_sample_rate(args.model_path)
    if target_sample_rate:
        print(f"Resampling audio to the model's training rate: {target_sample_rate} Hz")
    else:
        print(f"WARNING: no {TRAINING_METADATA_NAME} next to {args.model_path} and no "
              f"--resample-hz -- audio is used at its own rate, which is only correct if "
              f"it already matches whatever the model was trained on.")

    # Search audio has to be embedded with the model the HMM was trained on.
    embedding_model = load_training_embedding_model(args.model_path)
    if args.embedding_model is not None and args.embedding_model != embedding_model:
        raise SystemExit(f"--embedding-model {args.embedding_model} doesn't match the {embedding_model} "
                         f"embeddings {args.model_path} was trained on ({TRAINING_METADATA_NAME})")
    print(f"Embedding model (from {TRAINING_METADATA_NAME}): {embedding_model}")

    output_path = Path(args.output_path)
    wav_path = Path(args.wav_path)

    noise_pdf = None
    if args.noise_wav is not None:
        if args.noise_bayesian and args.noise_components is None:
            raise SystemExit("--noise-bayesian needs --noise-components (used as the "
                              "upper bound on components, not an exact count)")
        print("==========================================")
        print("Motif search: building noise model         ")
        print("==========================================")
        noise_pdf = build_noise_model(Path(args.noise_wav), output_path, embedding_model,
                                       n_components=args.noise_components, bayesian=args.noise_bayesian,
                                       var_floor=var_floor, var_scale=args.noise_var_scale, verbose=args.verbose,
                                       target_sample_rate=target_sample_rate)

    if wav_path.is_dir():
        wav_files = sorted(wav_path.glob("*.wav"))
        print(f"{args.wav_path} is a directory -- found {len(wav_files)} wav files")
        if not wav_files:
            print("Nothing to search, exiting")
            return
        # one motif_hits.csv/embeddings.pkl/submodel_<n>_hits.wav set per
        # wav file, namespaced under output_path/<wav stem>/ so files
        # can't collide with each other's output. noise_pdf (if any) is
        # built once above and reused across every file.
        for i, wav_file in enumerate(wav_files):
            print("==========================================")
            print(f"[{i + 1}/{len(wav_files)}] {wav_file.name}")
            print("==========================================")
            find_in_file(wav_file, output_path / wav_file.stem, hmm, n_states, n_models, embedding_model,
                         noise_pdf=noise_pdf, verbose=args.verbose, hit_gap_seconds=args.hit_gap_seconds,
                         target_sample_rate=target_sample_rate, require_full_match=args.require_full_match)
    else:
        output_path.mkdir(parents=True, exist_ok=True)
        find_in_file(wav_path, output_path, hmm, n_states, n_models, embedding_model, noise_pdf=noise_pdf,
                     verbose=args.verbose, hit_gap_seconds=args.hit_gap_seconds,
                     target_sample_rate=target_sample_rate, require_full_match=args.require_full_match)

    print("==========================================")
    print("Done")
    print("==========================================")


def run_embed(args):
    """
    `embed` -- factored out of `find`'s first step: embed one file (or every
    .wav in a directory, one output_path/<stem>/embeddings.pkl each) with no
    model needed, so `extend-candidates` has something to extract regions
    from before any motif model exists yet. Reuses the exact cache format
    `find` reads, so a later `find` pointed at the same output_path skips
    re-embedding entirely.
    """
    wav_path = Path(args.wav_path)
    output_path = Path(args.output_path)
    if wav_path.is_dir():
        wav_files = sorted(wav_path.glob("*.wav"))
        print(f"{args.wav_path} is a directory -- found {len(wav_files)} wav files")
        for i, wav_file in enumerate(wav_files):
            print("==========================================")
            print(f"[{i + 1}/{len(wav_files)}] {wav_file.name}")
            print("==========================================")
            embed_and_cache(wav_file, output_path / wav_file.stem, args.embedding_model, verbose=args.verbose,
                             target_sample_rate=args.resample_hz)
    else:
        embed_and_cache(wav_path, output_path, args.embedding_model, verbose=args.verbose, target_sample_rate=args.resample_hz)
    print("==========================================")
    print("Done")
    print("==========================================")


# Per-part cap for extend-candidates' l2 wavs: 2 GiB keeps well under the
# 4 GiB RIFF limit and under signed-32-bit readers too.
L2_WAV_MAX_BYTES = 2 ** 31


def run_extend_candidates(args):
    """
    `extend-candidates` -- grow a baked candidates.pkl (e.g. train's
    L2 candidates) with new candidates mined from already-embedded files:
    every contiguous non-NOISE run (find_non_noise_spans()) in each
    embeddings.pkl under embeddings_dir becomes one more candidate, appended
    to the baked pool. Written for `extend`'s "no combined candidates.pkl
    yet" stage, but takes plain local paths -- no Drive/handler awareness.

    When a file's embeddings.pkl has a sibling audio.wav (the mono audio it
    was embedded from), the same regions are also sliced out of that audio
    and written back out as l2_<timestamp>.csv/l2_<timestamp>.wav next to
    output_candidates_path -- one starts,stops-into-one-wav pair in exactly
    the format `train`'s own csv_path/wav_path input uses, so this cycle's
    freshly-mined material stays auditable/reusable on its own, not just
    buried as embeddings inside the merged candidates.pkl. Best-effort: a
    file with no audio.wav next to its embeddings.pkl still contributes its
    regions to candidates.pkl, just not to this csv/wav pair. Skipped
    entirely if no file has one.

    With --viterbi-smoothing the regions come from the classifier output
    smoothed by lib_phmm.viterbi_smoothing instead of its raw argmax, and
    the candidates carry the smoothed labels. Needs the class_probs the
    embeddings cache stores since they were added -- an older cache has to
    be re-embedded.
    """
    with open(args.baked_candidates_path, "rb") as f:
        baked = pkl.load(f)
    print(f"Loaded {len(baked)} baked candidates from {args.baked_candidates_path}")

    embeddings_root = Path(args.embeddings_dir)
    embeddings_files = sorted(embeddings_root.glob("*/embeddings.pkl"))
    if not embeddings_files:
        single = embeddings_root / "embeddings.pkl"
        if single.exists():
            embeddings_files = [single]
    print(f"Found {len(embeddings_files)} embeddings.pkl file(s) under {embeddings_root}")

    new_candidates = []
    # One row per non-NOISE region found; candidate_index (into the combined
    # pool) only for those long enough to become a candidate. A file with no
    # region at all still gets one empty row so it shows up with 0s.
    sources = [(i, "baked", None, None) for i in range(len(baked))]
    # Region audio is streamed straight into the l2 wav (16-bit PCM, as
    # torchaudio.save wrote it before) -- collecting every clip and
    # torch.cat-ing them at the end OOM-killed a ~99k-region run.
    output_path = Path(args.output_candidates_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # RIFF/WAV sizes are 32-bit (stdlib wave raises struct.error past
    # 4 GiB), so the regions are split over l2_<dt>_<part>.csv/.wav pairs,
    # each a self-contained starts,stops-into-one-wav input for train.
    dt = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    wav_out = None
    csv_rows = []
    cursor = 0
    part = 0
    n_regions_written = 0
    combined_sample_rate = None

    def close_part():
        wav_out.close()
        csv_part = output_path.parent / f"l2_{dt}_{part:03d}.csv"
        pd.DataFrame(csv_rows, columns=["starts", "stops"]).to_csv(csv_part, index=False)
        print(f"Wrote {len(csv_rows)} new-candidate region(s) to {csv_part.name} / {csv_part.stem}.wav")
    for path in embeddings_files:
        embeddings, classifications, step_samples, sample_rate, class_probs = load_embeddings_cache(path)
        if args.viterbi_smoothing:
            if class_probs is None:
                raise ValueError(f"{path} has no class probabilities (cached before they were stored) -- "
                                 f"re-embed it to use --viterbi-smoothing")
            classifications = viterbi_smoothing.smooth(class_probs)
        spans = find_non_noise_spans(classifications, min_size=args.min_region_frames)
        # .copy(): a bare slice is a view that keeps this file's whole
        # embeddings/classifications arrays alive for the rest of the run.
        extracted = []
        for start, stop in spans:
            segment = embeddings[start:stop].copy()
            extracted.append((segment, segment, classifications[start:stop].copy()))
        print(f"  {path.parent.name}: {len(extracted)} non-NOISE region(s) extracted from {len(embeddings)} windows")
        new_candidates.extend(extracted)
        used = {span: len(baked) + len(new_candidates) - len(extracted) + k for k, span in enumerate(spans)}
        found = find_non_noise_spans(classifications, min_size=1)
        sources.extend((used.get(span), path.parent.name, *span) for span in found)
        if not found:
            sources.append((None, path.parent.name, None, None))

        audio_path = path.parent / "audio.wav"
        if spans and audio_path.exists():
            if combined_sample_rate is None:
                combined_sample_rate = sample_rate
            elif combined_sample_rate != sample_rate:
                print(f"    WARNING: {path.parent.name}'s embeddings are {sample_rate} Hz but an "
                      f"earlier file's were {combined_sample_rate} Hz -- resampling to match so "
                      f"every region in the combined wav shares one rate")
            waveform = load_raw_resampled(audio_path, combined_sample_rate)
            n_samples = waveform.shape[1]
            for start, stop in spans:
                sample_start = min(start * step_samples, n_samples)
                sample_stop = min(stop * step_samples, n_samples)
                if sample_stop <= sample_start:
                    continue
                clip = waveform[0, sample_start:sample_stop]
                pcm = (clip.clamp(-1.0, 1.0) * 32767).to(torch.int16).numpy()
                if wav_out is not None and (cursor + len(pcm)) * 2 > L2_WAV_MAX_BYTES:
                    close_part()
                    part += 1
                    wav_out, csv_rows, cursor = None, [], 0
                if wav_out is None:
                    wav_out = wave.open(str(output_path.parent / f"l2_{dt}_{part:03d}.wav"), 'wb')
                    wav_out.setnchannels(1)
                    wav_out.setsampwidth(2)
                    wav_out.setframerate(combined_sample_rate)
                wav_out.writeframes(pcm.tobytes())
                csv_rows.append((cursor, cursor + len(pcm)))
                cursor += len(pcm)
                n_regions_written += 1
            del waveform

    combined = baked + new_candidates
    print(f"Combined candidate pool: {len(baked)} baked + {len(new_candidates)} new = {len(combined)}")

    with open(output_path, "wb") as f:
        pkl.dump(combined, f)
    print(f"Saved combined candidates to {output_path}")
    sources_path = output_path.parent / CANDIDATE_SOURCES_NAME
    pd.DataFrame(sources, columns=["candidate_index", "stem", "start_frame", "stop_frame"]) \
        .astype({"candidate_index": "Int64", "start_frame": "Int64", "stop_frame": "Int64"}) \
        .to_csv(sources_path, index=False)
    print(f"Saved per-candidate source recording to {sources_path}")

    if wav_out is not None:
        close_part()
        print(f"Wrote {n_regions_written} new-candidate region(s) over {part + 1} l2_{dt}_<part>.csv/.wav "
              f"pair(s) (same starts,stops-into-one-wav format train's csv_path/wav_path expects)")
    else:
        print("No audio.wav found next to any embeddings.pkl -- skipping l2_<timestamp>.csv/.wav output")


def run_train_candidates(args):
    """
    `train-candidates` -- fit a profile HMM from an already-built
    candidates.pkl (e.g. extend-candidates' combined pool) instead of from
    a CSV/wav pair: same DTW-filter + BIC-sweep discovery path `train` uses
    (fit_model_from_candidates()/score_candidates(), shared with `train`'s
    own "no cached model" branch), minus the CSV-derived spans/
    submodel_assignments.csv/submodel_<n>.wav export train also does --
    there's no single source wav to slice audio from here, since candidates
    can come from many different recordings.

    --sample-rate is required (not read from a wav header, since there
    isn't one file to read it from) and is only used to write the
    training_metadata.json sidecar next to the model, so a later `find`
    resamples search audio to match what these candidates were embedded at.
    """
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(args.candidates_path, "rb") as f:
        candidates = pkl.load(f)
    print(f"Loaded {len(candidates)} candidates from {args.candidates_path}")

    model_name = args.model_name or "phmm_extended.pkl"
    model_path = output_path / model_name

    save_training_metadata(output_path, args.sample_rate, args.candidates_path, args.embedding_model)

    dt = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    hmm, n_states, n_models, best, flank_dwell_frames, n_filtered = fit_model_from_candidates(candidates, args)
    scores_norm, paths, well_fits = score_candidates(candidates, hmm, n_states, n_models, best, n_filtered,
                                                      output_path, args, dt)

    model_record = {
        "hmm": hmm,
        "n_states": n_states,
        "n_models": n_models,
        "n_match_states": best["n_match_states"],
        "n_sub_models": best["n_sub_models"],
        "bic": best["bic"],
        "candidates_path": str(args.candidates_path),
        "n_candidates_total": len(candidates),
        "n_candidates_filtered": n_filtered,
        "max_match": args.max_match,
        "all_medoids": args.all_medoids,
        "variance": args.variance,
        "flank_dwell_frames": flank_dwell_frames,
        "flank_alpha": args.flank_alpha,
        "var_floor": args.var_floor,
        "run": dt,
    }
    with open(model_path, "wb") as f:
        pkl.dump(model_record, f)
    print(f"Saved model to {model_path}")

    pd.DataFrame({"candidate_index": best["medoid_ids"]}).to_csv(output_path / CANDIDATE_MEDOIDS_NAME, index=False)
    print(f"Saved the DTW medoids' candidate indices to {output_path / CANDIDATE_MEDOIDS_NAME}")

    print("==========================================")
    print("Done")
    print("==========================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train_parser = subparsers.add_parser("train", help="fit a profile HMM motif model from CSV-bounded candidate regions")
    train_parser.add_argument("csv_path", help="CSV with starts,stops sample offsets of full motif candidates")
    train_parser.add_argument("wav_path", help="wav file the CSV offsets index into")
    train_parser.add_argument("output_path", help="output directory for the model pickle and statistics")
    train_parser.add_argument("--model-name", default=None, help="filename for the saved model pickle, written under output_path (default: phmm_<wav stem>.pkl). If it already exists, it's loaded instead of recomputing DTW filtering + the sweep.")
    train_parser.add_argument("--max-match", type=int, default=MAX_MATCH, help=f"max sub-models the greedy sweep may try (BIC picks how many to keep) -- default {MAX_MATCH}. Cost is roughly O(max_match * filtered_candidates^2) per n_match_states value, so raising this much scales the whole sweep, not just the sub-model cap. Ignored if --all-medoids is set.")
    train_parser.add_argument("--all-medoids", action="store_true", help="skip greedy exemplar selection -- every DTW-filtered candidate becomes a sub-model unconditionally (n_sub_models = n_candidates_filtered). Only n_match_states is still BIC-picked. Much cheaper than raising --max-match to cover the whole filtered pool, since it skips the O(max_match * candidates^2) search entirely.")
    train_parser.add_argument("--variance", choices=VARIANCE_MODES, default="medoid", help="how sub-model emissions are estimated (see make_hmm()): 'medoid' (default) from each DTW-filter medoid alone; 'shared' keeps the medoid's states and means but gives every state of every sub-model one diagonal variance pooled from all leaf-cluster members aligned to their medoid; 'cluster' estimates each state's mean and variance from its medoid plus its --max-members nearest cluster members, shrunk towards the medoid mean / shared variance by --shrinkage pseudo-frames. Both pooled modes also pool the members' alignments into each sub-model's dwell/entry transitions.")
    train_parser.add_argument("--max-members", type=int, default=None, help="--variance shared/cluster: at most this many cluster members (nearest to the medoid by DTW first) per sub-model. Default 5 for cluster, so large clusters can't pull in other clusters' examples (on a held-out test this kept misassignments to the largest clusters at the medoid model's rate while raising own-cluster decoding; 20 gains more but roughly doubles that pull); default 50 for shared, enough frames for the one pooled variance without shipping the whole candidate pool to every sweep worker")
    train_parser.add_argument("--shrinkage", type=float, default=10.0, help="--variance cluster only: pseudo-frames pulling each state's mean towards its medoid's and its variance towards the shared variance, so states with few member frames stay close to the medoid (default 10)")
    train_parser.add_argument("--dtw-warping-band", type=int, default=2, help="Sakoe-Chiba warping band for DTW distance (frames) -- default 2, the best k-medoids setting for the rate1 embeddings in analysis_notebooks/DtwKmedoidsLoopRateEval.ipynb")
    train_parser.add_argument("--dtw-rel-band", type=float, default=0.0, help="> 0: the DTW band follows the (0,0)-(n,m) diagonal and is this fraction of the longer sequence wide (at least --dtw-warping-band), instead of a band around i == j widened to the length difference, which lets a longer whistle's extra loops match cheaply. 0 (default) keeps the original band")
    train_parser.add_argument("--dtw-length-penalty", type=float, default=0.0, help="add this times |log(n/m)| to every DTW distance, so a length ratio costs something on its own (0 = off, the default)")
    train_parser.add_argument("--dtw-epochs", type=int, default=20, help="max k-medoids refinement epochs per split")
    train_parser.add_argument("--dtw-restarts", type=int, default=10, help="random (anchor, sample) restarts tried per k-medoids split, keeping the densest -- more restarts cost more but rarely hurt quality, since a single random split only has roughly a coin-flip's chance of beating its parent's density on real DTW distances")
    train_parser.add_argument("--dtw-density-tolerance", type=float, default=0.05, help="fractional slack below the parent's density a child may still have and keep splitting (0.05 = up to 5%% less dense than its parent still counts as an improvement) -- higher keeps more, finer medoids; 0 requires a child to be strictly denser than its parent")
    train_parser.add_argument("--dtw-norm", choices=["path", "length", "none"], default="path", help="how the summed DTW cost becomes a distance for medoid filtering: 'path' divides by warp-path length (default; rewards long warp paths over cheap cells and hides duration differences), 'length' divides by n + m (fixed per pair), 'none' keeps the raw sum")
    train_parser.add_argument("--dtw-zscore", action="store_true", help="z-score each embedding dimension across all frames in the candidate pool before DTW medoid filtering, so a few high-variance dimensions don't dominate the frame distance. Only affects which medoids are picked -- the HMM is still built from the unscaled embeddings")
    train_parser.add_argument("--dtw-max-candidates", type=int, default=DTW_MAX_CANDIDATES, help=f"cluster at most this many candidates (a uniform random sample, seeded by --dtw-seed) in the DTW medoid filter -- its distance table and medoid search are quadratic in the pool size (~80 GB and days at 100k candidates). With --variance shared/cluster, the rest join their DTW-nearest medoid's cluster. Default {DTW_MAX_CANDIDATES}; 0 disables the cap")
    train_parser.add_argument("--dtw-seed", type=int, default=0, help="random seed for --dtw-max-candidates' sample")
    train_parser.add_argument("--min-match-states", type=int, default=MIN_STATES, help=f"floor for the BIC n_match_states sweep (default {MIN_STATES}) -- n_match_states is the cap on piecewise segments used to compress each candidate (see top_k_switchpoints()/make_hmm()), so raising this floor forces the sweep to only consider models rich enough to represent motifs with more turns/segments than the default floor allows. Useful with --all-medoids: count_params()'s BIC penalty scales with n_sub_models * n_match_states, so a large n_sub_models pool can make BIC floor n_match_states at the sweep's minimum regardless of true motif complexity -- raising this floor is how to override that.")
    train_parser.add_argument("--well-fit-threshold", type=float, default=34, help="per-sequence normalized Viterbi score below which a candidate counts as well-fit")
    train_parser.add_argument("--embedding-model", choices=list(EMBEDDING_MODELS), default=DEFAULT_EMBEDDING_MODEL, help=f"embedding/classifier model to embed audio with: {{{', '.join(EMBEDDING_MODELS)}}} (default {DEFAULT_EMBEDDING_MODEL}). Recorded in training_metadata.json so find embeds search audio with the same model. candidates.pkl in output_path is reused regardless -- delete it after switching models.")
    train_parser.add_argument("--verbose", action="store_true", help="log progress while embedding candidates and while decoding the full candidate pool against the final model")
    train_parser.add_argument("--flank-dwell-frames", type=float, default=None, help="target expected N/C flank dwell length in frames -- default: mean candidate length (printed at startup), since candidates carry little/no real NOISE for nn/cc to learn from otherwise")
    train_parser.add_argument("--flank-alpha", type=float, default=500.0, help="pseudocount weight for the flank dwell prior -- higher pulls closer to --flank-dwell-frames, lower lets any real observed NOISE counts matter more")
    train_parser.add_argument("--var-floor", type=float, default=VAR_FLOOR, help=f"lower bound on every state variance of the sub-models (compress()/make_hmm()) -- default {VAR_FLOOR}. Set it relative to the embedding scale: the Gemma models' embeddings are unit length, so their per-dimension variance is far below the default. Recorded in the model so find floors its noise model the same way")
    train_parser.add_argument("--require-full-match", action="store_true", help="disallow partial matches everywhere train decodes: the BIC sweep's per-candidate trial scoring, the final full-candidate-pool scoring pass (metrics.csv/well_fit/submodel_assignments.csv), all of it. Same meaning as find's --require-full-match (see there) -- a submodel's match-state chain must run true start to true end, no entering/exiting at an interior state. Off by default. Set this to the same value you'll pass to find, so model selection and quality metrics are computed the way the model will actually be decoded, instead of picking/scoring under lenient partial-match rules and then deploying under a stricter one.")

    find_parser = subparsers.add_parser("find", help="search a fitted model's motifs in a (potentially large) recording")
    find_parser.add_argument("model_path", help="model pickle produced by `train` (e.g. output_dir/phmm_l2.pkl)")
    find_parser.add_argument("wav_path", help="recording to search for motifs, or a directory of .wav files to search each of independently (one output_path/<wav stem>/ subfolder per file)")
    find_parser.add_argument("output_path", help="output directory for motif_hits.csv, embeddings.pkl cache, and submodel_<n>_hits.wav (any submodel_*_hits.wav left here from a prior find run against this output_path is cleared before this run's clips are written)")
    find_parser.add_argument("--verbose", action="store_true", help="log progress while embedding the target file")
    find_parser.add_argument("--embedding-model", choices=list(EMBEDDING_MODELS), default=None, help=f"embedding model to embed search and --noise-wav audio with. Normally omitted: it's read from {TRAINING_METADATA_NAME} next to the model (whisper if absent), since it has to be the one the model was trained on -- passing a different one is an error. Cached embeddings.pkl/noise_embeddings.pkl in output_path are reused regardless, so use a fresh output_path per embedding model.")
    find_parser.add_argument("--repeat-prob", type=float, default=0.999, help="probability of looping back (E->J->B) to keep scanning for another occurrence after a hit, instead of exiting to background forever (E->C, a dead end in this topology) -- overrides the trained ec/ej, which come from single-occurrence training candidates and are unusable for scanning a long file as-is (see run_find()'s comment). Default strongly favors continuing to scan.")
    find_parser.add_argument("--gap-dwell-frames", type=float, default=100.0, help="expected background gap (in frames) the model should tolerate between two motif occurrences before giving up on finding another one nearby -- overrides jj/jb, hardcoded elsewhere to a ~1-frame dwell (fine within training, unusable for scanning a file with real gaps between hits). Generous default: underestimating this risks missing real hits, overestimating mainly costs a bit of false-positive risk once inside a real match.")
    find_parser.add_argument("--noise-wav", default=None, help="optional recording of background/non-motif audio. If given, N/J/C (background states) get a real emission model -- a MixtureModel fit to this file's embeddings (see --noise-components) -- competing against match states for each frame, instead of being silent/transition-only. This is what actually fixes segments bleeding into surrounding noise (widened start/stop spans), which --repeat-prob/--gap-dwell-frames don't touch at all (those only control whether to look for another occurrence, not how tightly one occurrence's span is drawn). Ad hoc for this run only -- never touches train/processing.py or the saved model. Omit to keep today's behavior exactly.")
    find_parser.add_argument("--noise-components", type=int, default=None, help="number of Gaussian components (k) for the --noise-wav mixture model. Omit for a single Gaussian fit directly (mean/var, no EM) -- the default. Otherwise fits sklearn.mixture.GaussianMixture(n_components=k) with exactly k components, or -- with --noise-bayesian -- BayesianGaussianMixture using k as an upper bound instead of an exact count. Ignored if --noise-wav isn't set.")
    find_parser.add_argument("--noise-bayesian", action="store_true", help="use sklearn.mixture.BayesianGaussianMixture (Dirichlet process prior) instead of a plain GaussianMixture for --noise-components -- its own weight-concentration prior drives unneeded components' weights toward ~0 on its own, so --noise-components acts as an upper bound rather than a count you have to get exactly right. Requires --noise-components (used as that upper bound).")
    find_parser.add_argument("--noise-var-scale", type=float, default=1.0, help="multiply every fitted noise-model covariance (after the var_floor clamp) by this factor. >1 widens the noise Gaussians so background scores competitively against match states over a larger region of embedding space -- a quick way to fight motif segments bleeding into noise without collecting more/broader --noise-wav recordings. Too high starts eating real motif frames into background instead. Default 1.0 (no change). Ignored if --noise-wav isn't set.")
    find_parser.add_argument("--hit-gap-seconds", type=float, default=0.5, help="digital silence (in seconds) inserted between consecutive hits when concatenating each submodel_<n>_hits.wav clip, so occurrence boundaries are audible/visible in a waveform view instead of every hit running seamlessly into the next. 0 disables the gap (old back-to-back behavior).")
    find_parser.add_argument("--resample-hz", type=int, default=None, help=f"resample search and --noise-wav audio to this rate before embedding. Normally you don't pass this: the rate is read from {TRAINING_METADATA_NAME} next to the model, written by `train`, so it matches whatever that model was trained on. Nothing else in the pipeline resamples -- process() hands raw native-rate samples to the Whisper feature extractor while declaring CONFIG['sampling_rate'] -- so searching audio at a rate the model wasn't trained on silently shifts it in pitch/time and degrades every match. Use this only to override the sidecar, or for a model that predates it.")
    find_parser.add_argument("--var-floor", type=float, default=None, help="lower bound on every --noise-wav noise-model variance. Normally omitted: the floor the model was trained with (train's --var-floor, else 0.1), so motif and background states are floored the same way")
    find_parser.add_argument("--require-full-match", action="store_true", help="disallow partial matches: by default a submodel's match-state chain can be entered or exited at any interior state (e.g. matching only the middle of a motif, skipping its start and/or end), because every match state has some trained probability of being a direct entry/exit point from B/to E. With this flag, a match must run the complete chain, true first state to true last state -- no skipping in or out. Self-transitions (dwelling on one state) are unaffected either way, since that's time-stretching an aligned position, not skipping past it. Forwards to phmm.viterbi()'s require_full_match.")

    embed_parser = subparsers.add_parser("embed", help="embed a file (or directory of files) and cache the result -- find's first step, factored out so it can run with no model yet")
    embed_parser.add_argument("wav_path", help="recording to embed, or a directory of .wav files to embed each of independently (one output_path/<wav stem>/ subfolder per file)")
    embed_parser.add_argument("output_path", help="output directory for embeddings.pkl (same cache format/location `find` reads -- a later `find` against this output_path skips re-embedding)")
    embed_parser.add_argument("--verbose", action="store_true", help="log progress while embedding")
    embed_parser.add_argument("--embedding-model", choices=list(EMBEDDING_MODELS), default=DEFAULT_EMBEDDING_MODEL, help=f"embedding/classifier model to embed audio with: {{{', '.join(EMBEDDING_MODELS)}}} (default {DEFAULT_EMBEDDING_MODEL}). Must match whatever candidates.pkl/model these embeddings will be combined with or searched against. An existing embeddings.pkl in output_path is reused regardless.")
    embed_parser.add_argument("--resample-hz", type=int, default=None, help="resample audio to this rate before embedding. Pass the rate whatever candidates.pkl/model this embedding will be combined with or searched against was itself embedded at -- nothing in this pipeline resamples on its own otherwise.")

    extend_candidates_parser = subparsers.add_parser("extend-candidates", help="grow a baked candidates.pkl with new candidates mined from already-embedded files' non-NOISE regions")
    extend_candidates_parser.add_argument("baked_candidates_path", help="existing candidates.pkl to extend (e.g. train's L2 candidates.pkl)")
    extend_candidates_parser.add_argument("embeddings_dir", help="directory containing one <stem>/embeddings.pkl per file (as written by `embed`'s directory mode), or a single embeddings.pkl directly inside it. If a <stem>/audio.wav (the mono audio that embeddings.pkl was embedded from) sits alongside it, that file's new regions are also sliced out and written to l2_<timestamp>.csv/.wav next to output_candidates_path, in the same starts,stops-into-one-wav format train's own input uses.")
    extend_candidates_parser.add_argument("output_candidates_path", help="where to write the combined candidates.pkl (l2_<timestamp>.csv/.wav, if any audio.wav was found, are written into this same directory)")
    extend_candidates_parser.add_argument("--min-region-frames", type=int, default=10, help="shortest contiguous non-NOISE run (in frames) to keep as a new candidate -- shorter runs are dropped as noise-classifier blips. Matches lib_phmm.signals.bounded_regions()'s own default.")
    extend_candidates_parser.add_argument("--viterbi-smoothing", action="store_true", help="mine regions from the classifier output smoothed by lib_phmm.viterbi_smoothing (HMM over the classifier's probabilities that favours staying in a whistle, then NOISE gaps of up to 6 frames between signal closed) instead of its raw per-frame argmax, whose single-frame NOISE flicker cuts whistles into fragments. Needs embeddings.pkl files written with class probabilities (re-embed older caches). Off by default.")

    train_candidates_parser = subparsers.add_parser("train-candidates", help="fit a profile HMM directly from a candidates.pkl (e.g. extend-candidates' combined pool), no CSV/wav required")
    train_candidates_parser.add_argument("candidates_path", help="candidates.pkl to train on")
    train_candidates_parser.add_argument("output_path", help="output directory for the model pickle and statistics")
    train_candidates_parser.add_argument("--sample-rate", type=int, required=True, help="the rate these candidates were embedded at -- written into training_metadata.json next to the model so a later `find` resamples search audio to match (there's no single source wav to read this from, unlike `train`)")
    train_candidates_parser.add_argument("--model-name", default=None, help="filename for the saved model pickle, written under output_path (default: phmm_extended.pkl)")
    train_candidates_parser.add_argument("--max-match", type=int, default=MAX_MATCH, help=f"max sub-models the greedy sweep may try (BIC picks how many to keep) -- default {MAX_MATCH}. Ignored if --all-medoids is set.")
    train_candidates_parser.add_argument("--all-medoids", action="store_true", help="skip greedy exemplar selection -- every DTW-filtered candidate becomes a sub-model unconditionally. Only n_match_states is still BIC-picked.")
    train_candidates_parser.add_argument("--variance", choices=VARIANCE_MODES, default="medoid", help="how sub-model emissions are estimated (see make_hmm()): 'medoid' (default) from each DTW-filter medoid alone; 'shared' keeps the medoid's states and means but gives every state of every sub-model one diagonal variance pooled from all leaf-cluster members aligned to their medoid; 'cluster' estimates each state's mean and variance from its medoid plus its --max-members nearest cluster members, shrunk towards the medoid mean / shared variance by --shrinkage pseudo-frames. Both pooled modes also pool the members' alignments into each sub-model's dwell/entry transitions.")
    train_candidates_parser.add_argument("--max-members", type=int, default=None, help="--variance shared/cluster: at most this many cluster members (nearest to the medoid by DTW first) per sub-model. Default 5 for cluster, so large clusters can't pull in other clusters' examples (on a held-out test this kept misassignments to the largest clusters at the medoid model's rate while raising own-cluster decoding; 20 gains more but roughly doubles that pull); default 50 for shared, enough frames for the one pooled variance without shipping the whole candidate pool to every sweep worker")
    train_candidates_parser.add_argument("--shrinkage", type=float, default=10.0, help="--variance cluster only: pseudo-frames pulling each state's mean towards its medoid's and its variance towards the shared variance, so states with few member frames stay close to the medoid (default 10)")
    train_candidates_parser.add_argument("--dtw-warping-band", type=int, default=2, help="Sakoe-Chiba warping band for DTW distance (frames) -- default 2, the best k-medoids setting for the rate1 embeddings in analysis_notebooks/DtwKmedoidsLoopRateEval.ipynb")
    train_candidates_parser.add_argument("--dtw-rel-band", type=float, default=0.0, help="> 0: the DTW band follows the (0,0)-(n,m) diagonal and is this fraction of the longer sequence wide (at least --dtw-warping-band), instead of a band around i == j widened to the length difference, which lets a longer whistle's extra loops match cheaply. 0 (default) keeps the original band")
    train_candidates_parser.add_argument("--dtw-length-penalty", type=float, default=0.0, help="add this times |log(n/m)| to every DTW distance, so a length ratio costs something on its own (0 = off, the default)")
    train_candidates_parser.add_argument("--dtw-epochs", type=int, default=20, help="max k-medoids refinement epochs per split")
    train_candidates_parser.add_argument("--dtw-restarts", type=int, default=10, help="random (anchor, sample) restarts tried per k-medoids split, keeping the densest -- more restarts cost more but rarely hurt quality, since a single random split only has roughly a coin-flip's chance of beating its parent's density on real DTW distances")
    train_candidates_parser.add_argument("--dtw-density-tolerance", type=float, default=0.05, help="fractional slack below the parent's density a child may still have and keep splitting (0.05 = up to 5%% less dense than its parent still counts as an improvement) -- higher keeps more, finer medoids; 0 requires a child to be strictly denser than its parent")
    train_candidates_parser.add_argument("--dtw-norm", choices=["path", "length", "none"], default="path", help="how the summed DTW cost becomes a distance for medoid filtering: 'path' divides by warp-path length (default; rewards long warp paths over cheap cells and hides duration differences), 'length' divides by n + m (fixed per pair), 'none' keeps the raw sum")
    train_candidates_parser.add_argument("--dtw-zscore", action="store_true", help="z-score each embedding dimension across all frames in the candidate pool before DTW medoid filtering, so a few high-variance dimensions don't dominate the frame distance. Only affects which medoids are picked -- the HMM is still built from the unscaled embeddings")
    train_candidates_parser.add_argument("--dtw-max-candidates", type=int, default=DTW_MAX_CANDIDATES, help=f"cluster at most this many candidates (a uniform random sample, seeded by --dtw-seed) in the DTW medoid filter -- its distance table and medoid search are quadratic in the pool size (~80 GB and days at 100k candidates). With --variance shared/cluster, the rest join their DTW-nearest medoid's cluster. Default {DTW_MAX_CANDIDATES}; 0 disables the cap")
    train_candidates_parser.add_argument("--dtw-seed", type=int, default=0, help="random seed for --dtw-max-candidates' sample")
    train_candidates_parser.add_argument("--min-match-states", type=int, default=MIN_STATES, help=f"floor for the BIC n_match_states sweep (default {MIN_STATES}) -- see train's --min-match-states for why this matters especially with --all-medoids")
    train_candidates_parser.add_argument("--well-fit-threshold", type=float, default=34, help="per-sequence normalized Viterbi score below which a candidate counts as well-fit")
    train_candidates_parser.add_argument("--embedding-model", choices=list(EMBEDDING_MODELS), default=DEFAULT_EMBEDDING_MODEL, help=f"embedding/classifier model to embed audio with: {{{', '.join(EMBEDDING_MODELS)}}} (default {DEFAULT_EMBEDDING_MODEL}). Has to be the model candidates_path was embedded with (it isn't recorded in candidates.pkl) -- written into training_metadata.json so find embeds search audio the same way.")
    train_candidates_parser.add_argument("--verbose", action="store_true", help="log progress while decoding the full candidate pool against the final model")
    train_candidates_parser.add_argument("--flank-dwell-frames", type=float, default=None, help="target expected N/C flank dwell length in frames -- default: mean candidate length (printed at startup)")
    train_candidates_parser.add_argument("--flank-alpha", type=float, default=500.0, help="pseudocount weight for the flank dwell prior")
    train_candidates_parser.add_argument("--var-floor", type=float, default=VAR_FLOOR, help=f"lower bound on every state variance of the sub-models (compress()/make_hmm()) -- default {VAR_FLOOR}. Set it relative to the embedding scale: the Gemma models' embeddings are unit length, so their per-dimension variance is far below the default. Recorded in the model so find floors its noise model the same way")
    train_candidates_parser.add_argument("--require-full-match", action="store_true", help="disallow partial matches everywhere this decodes -- see train's --require-full-match")

    args = parser.parse_args()
    if args.mode == "train":
        run_train(args)
    elif args.mode == "find":
        run_find(args)
    elif args.mode == "embed":
        run_embed(args)
    elif args.mode == "extend-candidates":
        run_extend_candidates(args)
    elif args.mode == "train-candidates":
        run_train_candidates(args)
