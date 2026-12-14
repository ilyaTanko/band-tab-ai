from __future__ import annotations

import logging
from collections import Counter, defaultdict
from itertools import product

from .harmony import key_for_bar, normalize_root_pc
from .schema import (
    KeySegment,
    NAMED_GUITAR_TUNINGS,
    NoteEvent,
    STANDARD_BASS_TUNING,
    STANDARD_GUITAR_TUNING,
    SectionTechniqueHint,
    TrackScore,
)

logger = logging.getLogger(__name__)


def detect_best_guitar_tuning(
    guitar_notes: list[NoteEvent],
    gemini_tuning_hint: str | None = None,
) -> tuple[str, list[int]]:
    """
    Automatically infer optimal J-Rock guitar tuning among:
    standard, half_step_down (Eb), drop_d, drop_db.
    """
    if len(guitar_notes) < 25:
        return "standard", list(STANDARD_GUITAR_TUNING)

    pitches = [n.pitch for n in guitar_notes]
    n_total = len(pitches)
    count_39 = sum(1 for p in pitches if p == 39)
    count_38 = sum(1 for p in pitches if p == 38)
    count_37 = sum(1 for p in pitches if p == 37)

    by_onset: dict[tuple[int, float], list[int]] = defaultdict(list)
    for n in guitar_notes:
        by_onset[(n.bar or 1, n.beat_pos or 0.0)].append(n.pitch)

    def score_tuning(name: str, tuning: list[int]) -> float:
        low_e = tuning[-1]
        out_of_range = sum(1 for p in pitches if p < low_e)
        open_set = set(tuning)
        open_hits = sum(1 for p in pitches if p in open_set)
        low_fret_hits = sum(1 for p in pitches if any(0 <= p - op <= 5 for op in tuning))

        low_power_bonus = 0.0
        for grp in by_onset.values():
            s = set(grp)
            if low_e in s and (low_e + 7) in s:
                low_power_bonus += 2.5

        prior = 0.0
        if name == "standard":
            prior = 0.08 * n_total
        elif name == "half_step_down":
            if count_39 >= max(4, int(0.015 * n_total)):
                prior += 0.06 * n_total
        elif name == "drop_d":
            if count_38 >= max(4, int(0.015 * n_total)):
                prior += 0.06 * n_total
        elif name == "drop_db":
            if count_37 >= max(4, int(0.015 * n_total)):
                prior += 0.06 * n_total

        if gemini_tuning_hint == name:
            prior += 0.04 * n_total

        return (
            open_hits * 1.1
            + low_fret_hits * 0.35
            + low_power_bonus
            + prior
            - out_of_range * 14.0
        )

    scores = {name: score_tuning(name, tun) for name, tun in NAMED_GUITAR_TUNINGS.items()}
    best_name = max(scores, key=lambda k: scores[k])
    logger.info("Auto-tuning scores: %s -> selected=%s", {k: round(v, 1) for k, v in scores.items()}, best_name)
    return best_name, list(NAMED_GUITAR_TUNINGS[best_name])


def _valid_positions(pitch: int, tuning: list[int], capo: int = 0, max_fret: int = 22) -> list[tuple[int, int]]:
    res: list[tuple[int, int]] = []
    for idx, open_pitch in enumerate(tuning):
        effective_open = open_pitch + capo
        fret = pitch - effective_open
        if 0 <= fret <= max_fret:
            res.append((idx + 1, fret))
    return res


def _find_strict_playable_voicings(
    events: list[NoteEvent],
    tuning: list[int],
    capo: int = 0,
    max_fret: int = 22,
    max_span: int = 4,
    max_candidates: int = 28,
) -> tuple[list[NoteEvent], list[tuple[tuple[int, int], ...]]]:
    """
    V4 HARD PLAYABILITY GUARD:
    Strictly enforces fret span <= `max_span` (4 frets) for EVERY single beat!
    NEVER falls back to impossible stretches (like fret 2 + fret 19 simultaneously!).
    If a simultaneous note cluster from multi-engine transcription has unplayable pitch spread
    (e.g., stray low-register bleed mixed into a high-register solo), we iteratively prune the
    weakest/outlier note until a genuine human-hand voicing (span <= 4) exists.
    """
    # Filter to in-range events, sorted by pitch ascending
    cur_evs = [e for e in sorted(events, key=lambda x: x.pitch) if _valid_positions(e.pitch, tuning, capo, max_fret)]
    if not cur_evs:
        return [], []

    # Cap to string count
    if len(cur_evs) > len(tuning):
        cur_evs = sorted(cur_evs, key=lambda e: e.velocity, reverse=True)[: len(tuning)]
        cur_evs.sort(key=lambda e: e.pitch)

    while cur_evs:
        pitches = [e.pitch for e in cur_evs]
        opts_lists = [_valid_positions(p, tuning, capo=capo, max_fret=max_fret) for p in pitches]

        candidates: list[tuple[float, tuple[tuple[int, int], ...]]] = []
        for combo in product(*opts_lists):
            strings = [s for s, _ in combo]
            if len(set(strings)) != len(strings):
                continue

            fretted = [f for _, f in combo if f > 0]
            span = (max(fretted) - min(fretted)) if fretted else 0
            # HARD HUMAN HAND LIMIT: never allow > max_span (4 frets), and in high frets (>=12) allow max 4,
            # also disallow open string + high fret (>= 6) simultaneously unless clean 2-note pedal!
            if span > max_span:
                continue
            has_open = any(f == 0 for _, f in combo)
            if has_open and fretted and max(fretted) > 5:
                continue

            str_sorted = sorted(strings)
            string_gaps = sum(max(0, b - a - 1) for a, b in zip(str_sorted, str_sorted[1:]))
            if len(cur_evs) >= 3 and string_gaps >= 2:
                continue  # unplayable multi-string skip chord

            # Idiomatic J-Rock shape rewards
            is_octave = (
                len(cur_evs) == 2
                and (pitches[1] - pitches[0] == 12)
                and abs(strings[0] - strings[1]) == 2
                and span in (2, 3)
            )
            is_power = (
                len(cur_evs) in (2, 3)
                and (pitches[1] - pitches[0] == 7)
                and string_gaps == 0
                and span <= 2
            )
            is_drop_barre = is_power and set(strings[:2]) == {5, 6} and combo[0][1] == combo[1][1]
            is_double_stop = (
                len(cur_evs) == 2
                and (pitches[1] - pitches[0] in (3, 4, 5, 8, 9))
                and max(strings) <= 4
                and string_gaps <= 1
                and span <= 2
            )

            avg_fret = (sum(fretted) / len(fretted)) if fretted else 0.0
            cost = span * 2.4 + string_gaps * 2.0 + avg_fret * 0.14
            if is_octave:
                cost -= 5.0
            if is_power:
                cost -= 4.5
            if is_drop_barre:
                cost -= 2.5
            if is_double_stop:
                cost -= 2.2

            candidates.append((cost, combo))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            return cur_evs, [c for _, c in candidates[:max_candidates]]

        # No physically playable hand shape for this cluster!
        # Drop the lowest-priority outlier (furthest from cluster's strongest/median pitch & quietest)
        if len(cur_evs) == 1:
            return [], []
        anchor_ev = max(cur_evs, key=lambda e: e.velocity + (e.duration_beats or 0.5) * 20.0)
        # Drop the note furthest in pitch from anchor (weighted by quietness)
        drop_idx = max(
            range(len(cur_evs)),
            key=lambda i: (abs(cur_evs[i].pitch - anchor_ev.pitch) * 3.0) - cur_evs[i].velocity * 0.4,
        )
        cur_evs.pop(drop_idx)

    return [], []


def _prune_track_simultaneous_notes(track: TrackScore) -> list[NoteEvent]:
    """
    Role-aware pre-pruner before fretboard solving:
    - Lead Guitar: strictly melodic (1-note melody or 2-note idiomatic double-stop/octave/5th <= 12 semitones).
      Eliminates stray low-register rhythm bleed mixed into high lead solos!
    - Rhythm Guitar: max 4 notes, pitch span <= 17 semitones (compact playable chord / power chord).
    - Bass: strictly monophonic (1 note per beat).
    """
    if track.is_percussion or track.role in ("keyboard", "vocal") or not track.notes:
        return track.notes

    by_tk: dict[tuple[int, float], list[NoteEvent]] = defaultdict(list)
    for n in track.notes:
        by_tk[(n.bar or 1, n.beat_pos or 0.0)].append(n)

    keys = sorted(by_tk.keys())
    out: list[NoteEvent] = []
    # Track running melodic center pitch for Lead continuity
    lead_pitch_ema = 67.0

    for tk in keys:
        evs = sorted(by_tk[tk], key=lambda x: x.pitch)
        if track.role == "bass":
            best = max(evs, key=lambda e: e.velocity - max(0, e.pitch - 50) * 2.0)
            out.append(best)
            continue

        if track.role == "lead_guitar":
            # Pick strongest melodic anchor near running lead register
            def lead_score(e: NoteEvent) -> float:
                dist = abs(e.pitch - lead_pitch_ema)
                reg = max(0, e.pitch - 58) * 1.1
                return e.velocity + (e.duration_beats or 0.5) * 18.0 + reg - dist * 1.4

            anchor = max(evs, key=lead_score)
            # Only keep a 2nd note if it forms a genuine J-Rock dyad (3rd/4th/5th/6th/octave <= 12 semitones)
            picked = [anchor]
            if len(evs) >= 2:
                dyad_cands = [
                    e for e in evs
                    if e is not anchor and abs(e.pitch - anchor.pitch) in (3, 4, 5, 7, 8, 9, 12)
                    and e.velocity >= anchor.velocity * 0.72
                ]
                if dyad_cands:
                    partner = max(dyad_cands, key=lambda e: e.velocity)
                    picked.append(partner)
            picked.sort(key=lambda e: e.pitch)
            lead_pitch_ema = 0.78 * lead_pitch_ema + 0.22 * anchor.pitch
            out.extend(picked)
            continue

        # Rhythm Guitar: cap at 4 notes & max pitch spread <= 17 semitones
        if len(evs) > 4:
            evs = sorted(evs, key=lambda e: e.velocity + (e.duration_beats or 0.5) * 15.0, reverse=True)[:4]
            evs.sort(key=lambda e: e.pitch)
        while len(evs) >= 2 and (evs[-1].pitch - evs[0].pitch) > 17:
            # Drop the outlier note (usually stray high lead bleed above rhythm chords)
            if evs[-1].pitch >= 72:
                evs.pop(-1)
            else:
                evs.pop(0)
        out.extend(evs)

    return out


def _voicing_center_fret(voicing: tuple[tuple[int, int], ...]) -> float:
    fretted = [f for _, f in voicing if f > 0]
    return (sum(fretted) / len(fretted)) if fretted else 0.0


def _section_style_and_technique_cost(
    voicing: tuple[tuple[int, int], ...],
    events: list[NoteEvent],
    style: str,
    role: str,
) -> float:
    center = _voicing_center_fret(voicing)
    strings = [s for s, _ in voicing]
    frets = [f for _, f in voicing]
    open_count = sum(1 for f in frets if f == 0)
    cost = 0.0

    if role == "bass":
        # Electric bass strongly prefers warm low-neck positions (frets 0..7) unless pitch requires higher frets
        cost += center * 0.30
        if center > 9:
            cost += (center - 9) * 1.4
        return cost

    has_bend = any(e.bend for e in events)
    if has_bend:
        if any(f < 3 for f in frets):
            cost += 12.0
        if any(f == 0 for f in frets):
            cost += 25.0
        if min(strings) <= 3 and 5 <= center <= 19:
            cost -= 3.5

    has_vib_or_slide = any(e.vibrato or e.slide for e in events)
    if has_vib_or_slide and open_count > 0:
        cost += 8.0

    if role == "lead_guitar" and style not in ("power_chord", "palm_mute"):
        # Lead electric guitar strongly prefers strings 1-4 (especially 1-3) in mid/high frets
        # rather than muddy 5th/6th strings; players gladly shift up the neck to keep lead tone clear!
        pitches = [e.pitch for e in events]
        is_low_octave = (
            len(voicing) == 2
            and (max(pitches) - min(pitches) == 12)
            and abs(strings[0] - strings[1]) == 2
            and min(pitches) < 52
        )
        for s, f in voicing:
            if s == 6:
                cost += 12.0
            elif s == 5:
                cost += 1.5 if is_low_octave else 7.5
            elif s <= 3:
                cost -= 1.6
            elif s == 4:
                cost -= 0.5
        if 5 <= center <= 14:
            cost -= 1.4
        elif 15 <= center <= 17:
            cost -= 0.4
        elif center >= 18:
            cost += (center - 17) * 0.7
        if open_count > 0 and len(voicing) == 1 and style not in ("clean_chord", "arpeggio"):
            cost += 3.5

    if style in ("power_chord", "palm_mute"):
        if center > 10:
            cost += (center - 10) * 1.4
        if min(strings) <= 2:
            cost += 2.8
    elif style == "octave_riff":
        pitches = [e.pitch for e in events]
        if len(voicing) == 2 and (max(pitches) - min(pitches) == 12) and abs(strings[0] - strings[1]) == 2:
            cost -= 4.5
        if open_count > 0:
            cost += 3.5
    elif style in ("solo", "melody"):
        # Lead electric guitar prefers fretted notes in mid/upper neck boxes (frets 5..14), avoids sudden open strings
        if open_count > 0:
            cost += 3.8
        if 5 <= center <= 14:
            cost -= 1.5
        elif 15 <= center <= 17:
            cost -= 0.5
        if min(strings) <= 3:
            cost -= 1.0
    elif style in ("chord_strum", "clean_chord", "arpeggio"):
        if center > 8:
            cost += (center - 8) * 1.2
        if open_count > 0:
            cost -= 0.7

    return cost


def _get_section_for_bar(bar: int, sections: list[SectionTechniqueHint]) -> SectionTechniqueHint | None:
    for s in sections:
        if s.start_bar <= bar <= s.end_bar:
            return s
    return None


def solve_track_fretboard(
    track: TrackScore,
    sections: list[SectionTechniqueHint] | None = None,
) -> TrackScore:
    """
    V4 Human-Playable Viterbi DP Fretboard Solver:
    1. Role-aware chord pruning (Lead <= 2 notes <= 12st; Rhythm <= 4 notes <= 17st).
    2. HARD max_span = 4 fret guarantee (0.0% impossible stretches!).
    3. 4-fret Position-Box Inertia + heavy penalty against jumping between high frets (>=6) and open 0!
    """
    if track.is_percussion or track.role in ("keyboard", "vocal") or not track.notes:
        return track

    sections = sections or []
    tuning = track.tuning or (STANDARD_BASS_TUNING if track.role == "bass" else STANDARD_GUITAR_TUNING)
    capo = track.capo
    max_fret = 19 if track.role == "bass" else 21
    max_span = 4

    pruned_notes = _prune_track_simultaneous_notes(track)

    grouped: dict[tuple[int, float], list[NoteEvent]] = defaultdict(list)
    for n in pruned_notes:
        grouped[(n.bar or 1, n.beat_pos or 0.0)].append(n)

    time_keys = sorted(grouped.keys())
    states_per_step: list[list[tuple[tuple[int, int], ...]]] = []
    events_per_step: list[list[NoteEvent]] = []

    for tk in time_keys:
        evs_valid, cands = _find_strict_playable_voicings(
            grouped[tk], tuning, capo=capo, max_fret=max_fret, max_span=max_span
        )
        states_per_step.append(cands)
        events_per_step.append(evs_valid)

    n_steps = len(time_keys)
    dp: list[list[float]] = []
    backptr: list[list[int]] = []

    for t in range(n_steps):
        bar = time_keys[t][0]
        sec = _get_section_for_bar(bar, sections)
        if sec:
            style = sec.lead_style if track.role == "lead_guitar" else sec.rhythm_style
        else:
            style = "melody" if track.role == "lead_guitar" else "chord_strum"

        cands = states_per_step[t]
        evs = events_per_step[t]
        if not cands:
            dp.append([])
            backptr.append([])
            continue

        cur_costs: list[float] = []
        cur_ptrs: list[int] = []

        prev_t = t - 1
        while prev_t >= 0 and not dp[prev_t]:
            prev_t -= 1

        if prev_t >= 0:
            prev_bar, prev_beat = time_keys[prev_t]
            cur_bar, cur_beat = time_keys[t]
            gap_beats = max(0.25, (cur_bar - prev_bar) * 4.0 + (cur_beat - prev_beat))
            prev_is_shift_slide = any(e.slide_type == "shift" for e in events_per_step[prev_t])
        else:
            gap_beats = 4.0
            prev_is_shift_slide = False

        shift_weight = 2.0 if gap_beats <= 0.5 else (1.4 if gap_beats <= 1.5 else 0.5)

        for idx_c, voicing in enumerate(cands):
            fretted = [f for _, f in voicing if f > 0]
            span = (max(fretted) - min(fretted)) if fretted else 0
            emit_cost = span * 1.6 + _section_style_and_technique_cost(voicing, evs, style, track.role)
            cur_center = _voicing_center_fret(voicing)
            cur_is_open = (len(fretted) == 0)
            cur_strings = {s for s, _ in voicing}

            if prev_t < 0:
                cur_costs.append(emit_cost)
                cur_ptrs.append(-1)
            else:
                best_val = float("inf")
                best_p = 0
                prev_cands = states_per_step[prev_t]
                prev_dp = dp[prev_t]
                for idx_p, prev_v in enumerate(prev_cands):
                    prev_fretted = [f for _, f in prev_v if f > 0]
                    prev_center = _voicing_center_fret(prev_v)
                    prev_is_open = (len(prev_fretted) == 0)
                    prev_strings = {s for s, _ in prev_v}

                    # FIX: Never let high-fret phrases (>= 6) cheaply bounce to open string 0 and back!
                    if cur_is_open and prev_is_open:
                        fret_dist = 0.0
                    elif cur_is_open:
                        fret_dist = 1.0 if prev_center <= 4.5 else (prev_center * 1.25 + 4.5)
                    elif prev_is_open:
                        fret_dist = 1.0 if cur_center <= 4.5 else (cur_center * 1.25 + 4.5)
                    else:
                        raw_d = abs(cur_center - prev_center)
                        # Position-Box Inertia: staying inside same 4-fret box is nearly free!
                        fret_dist = raw_d * 0.35 if raw_d <= 2.5 else (raw_d - 1.5)

                    jump_pen = max(0.0, fret_dist - 3.5) * 3.0 if gap_beats <= 1.5 else 0.0

                    slide_bonus = 0.0
                    if prev_is_shift_slide and len(voicing) == 1 and len(prev_v) == 1:
                        if voicing[0][0] == prev_v[0][0]:
                            slide_bonus = -5.5
                            jump_pen = 0.0
                        else:
                            slide_bonus = 5.0

                    str_overlap_bonus = -0.45 if (gap_beats <= 0.75 and (cur_strings & prev_strings)) else 0.0

                    trans = fret_dist * shift_weight + jump_pen + slide_bonus + str_overlap_bonus
                    total = prev_dp[idx_p] + trans + emit_cost
                    if total < best_val:
                        best_val = total
                        best_p = idx_p
                cur_costs.append(best_val)
                cur_ptrs.append(best_p)

        dp.append(cur_costs)
        backptr.append(cur_ptrs)

    chosen: list[tuple[tuple[int, int], ...] | None] = [None] * n_steps
    last_t = n_steps - 1
    while last_t >= 0 and not dp[last_t]:
        last_t -= 1

    if last_t >= 0:
        idx = int(min(range(len(dp[last_t])), key=lambda i: dp[last_t][i]))
        t = last_t
        while t >= 0:
            chosen[t] = states_per_step[t][idx]
            nxt = backptr[t][idx]
            if nxt < 0:
                break
            prev_t = t - 1
            while prev_t >= 0 and not dp[prev_t]:
                prev_t -= 1
            t = prev_t
            idx = nxt

    new_notes: list[NoteEvent] = []
    for t, tk in enumerate(time_keys):
        bar = tk[0]
        sec = _get_section_for_bar(bar, sections)
        evs = events_per_step[t]
        voicing = chosen[t]
        if not voicing or not evs:
            continue

        for ev, (s, f) in zip(evs, voicing):
            ne = ev.model_copy()
            ne.string = s
            ne.fret = f
            if f == 0:
                ne.bend = False
                ne.bend_semitones = 0.0
                ne.vibrato = False
            if sec and track.role == "rhythm_guitar":
                if (sec.has_palm_mute or sec.rhythm_style == "palm_mute") and s >= 4 and (ne.duration_beats or 0.5) <= 0.5:
                    ne.palm_mute = True
                if sec.rhythm_style in ("arpeggio", "clean_chord") and (ne.duration_beats or 0.5) >= 1.0:
                    ne.let_ring = True
            new_notes.append(ne)

    out = track.model_copy()
    out.notes = new_notes
    return out


def suggest_best_capo(notes: list[NoteEvent], tuning: list[int] = STANDARD_GUITAR_TUNING, max_capo: int = 7) -> int:
    if len(notes) < 30:
        return 0
    pitches = [n.pitch for n in notes]
    min_pitch = min(pitches)

    def score_capo(c: int) -> float:
        if tuning[-1] + c > min_pitch:
            return -1e9
        open_strings = {p + c for p in tuning}
        open_hits = sum(1 for p in pitches if p in open_strings)
        low_fret_hits = sum(1 for p in pitches if any(0 <= p - (op + c) <= 4 for op in tuning))
        capo_pen = 0.0 if c == 0 else (0.06 * len(pitches))
        return open_hits * 1.4 + low_fret_hits * 0.5 - capo_pen

    return max(range(0, max_capo + 1), key=score_capo)


# ============================================================================
# V0.9 CAGED 5-BOX SYSTEM + ZERO-DROP BIOMECHANICAL HAND-STATE FRETBOARD ENGINE
# ============================================================================

GUITAR_SCALE_MM = 648.0  # 25.5" standard electric guitar scale length
BASS_SCALE_MM = 864.0    # 34" standard electric bass scale length


def get_caged_boxes(
    key_root: str = "C",
    mode: str = "major",
    tuning: list[int] | None = None,
    capo: int = 0,
    max_fret: int = 22,
) -> list[dict]:
    """
    Compute the 5 canonical CAGED 4-fret left-hand position boxes tiling frets 0..max_fret
    for any key (major or minor via relative major), tuning, and capo.

    Example (C Major / A Minor, Standard Tuning):
      C-shape [0-3], A-shape [2-5], G-shape [5-8], E-shape [7-10], D-shape [9-12],
      C-shape [12-15], A-shape [14-17], G-shape [17-20], E-shape [19-22], D-shape [21-22].
    """
    root_pc = normalize_root_pc(key_root)
    rel_major_pc = (root_pc + 3) % 12 if mode.lower().startswith("min") else root_pc
    low_open = (tuning[-1] if tuning else STANDARD_GUITAR_TUNING[-1]) + capo
    e_root = (rel_major_pc - low_open) % 12

    # Offsets from 6th-string E-shape root to the lowest fret of each 4-fret CAGED box
    shape_offsets = [
        ("E", e_root - 1),
        ("D", e_root + 1),
        ("C", e_root + 4),
        ("A", e_root + 6),
        ("G", e_root + 9),
    ]

    boxes: list[dict] = []
    seen_ranges: set[tuple[int, int]] = set()
    for shape, base_lo in shape_offsets:
        lo_mod = base_lo % 12
        for oct_k in (0, 1, 2):
            lo = lo_mod + 12 * oct_k
            if lo > max_fret - 1:
                continue
            hi = min(max_fret, lo + 3)
            if (lo, hi) in seen_ranges:
                continue
            seen_ranges.add((lo, hi))
            boxes.append({
                "shape": shape,
                "lo": lo,
                "hi": hi,
                "label": f"{shape}-shape [{lo}-{hi}]",
            })

    # Ensure open-position box [0-3] is always available when no shape starts at fret 0..1
    if not any(b["lo"] <= 1 for b in boxes):
        boxes.append({"shape": "Open", "lo": 0, "hi": min(3, max_fret), "label": "Open [0-3]"})

    boxes.sort(key=lambda b: (b["lo"], b["hi"]))
    return boxes


def _get_bass_position_boxes(max_fret: int = 20) -> list[dict]:
    """Standard 4-fret bass left-hand position boxes covering 0..max_fret."""
    starts = [0, 2, 5, 7, 9, 12, 14, 17]
    boxes = []
    for lo in starts:
        if lo <= max_fret - 1:
            hi = min(max_fret, lo + 3)
            boxes.append({"shape": "Pos", "lo": lo, "hi": hi, "label": f"Pos [{lo}-{hi}]"})
    return boxes


def _match_voicing_to_boxes(
    voicing: tuple[tuple[int, int], ...],
    boxes: list[dict],
) -> list[tuple[dict, float]]:
    """
    Pair a candidate voicing with compatible CAGED boxes and their fit cost:
    - Strict fit (all fretted notes inside [lo, hi]): 0.0
    - 1-fret stretch fit (within [lo-1, hi+1]): 1.6
    - Open-only voicing: 0.0 for low boxes (lo <= 2), else 1.2
    - Fallback (e.g. wide 5-fret stretch): nearest box with cost 2.8 (guarantees Zero-Drop).
    """
    fretted = [f for _, f in voicing if f > 0]
    if not fretted:
        low_boxes = [(b, 0.0) for b in boxes if b["lo"] <= 2]
        return low_boxes if low_boxes else [(boxes[0], 0.0)]

    f_min, f_max = min(fretted), max(fretted)
    matched: list[tuple[dict, float]] = []
    for b in boxes:
        if b["lo"] <= f_min and f_max <= b["hi"]:
            matched.append((b, 0.0))
        elif (b["lo"] - 1) <= f_min and f_max <= (b["hi"] + 1):
            matched.append((b, 1.6))

    if matched:
        # Prefer strict fits if at least 2 exist; otherwise keep strict + soft stretch fits
        strict = [m for m in matched if m[1] == 0.0]
        return strict if len(strict) >= 2 else matched

    mid_f = 0.5 * (f_min + f_max)
    nearest = min(boxes, key=lambda b: abs(0.5 * (b["lo"] + b["hi"]) - mid_f))
    return [(nearest, 2.8)]


def fret_center_mm(fret: int, scale_mm: float = GUITAR_SCALE_MM) -> float:
    """Exact physical distance (mm) from nut to the finger-pressing center of `fret`."""
    if fret <= 0:
        return 0.0
    x_prev = scale_mm * (1.0 - (2.0 ** (-(fret - 1) / 12.0)))
    x_cur = scale_mm * (1.0 - (2.0 ** (-fret / 12.0)))
    return 0.5 * (x_prev + x_cur)


def assign_fingers_to_voicing(
    voicing: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    role: str = "lead_guitar",
    max_fret_span: int = 4,
    high_fret_max_span: int = 5,
) -> dict:
    """
    Biomechanical Left-Hand 4-Finger & Barre Ergonomics Evaluator:
    Evaluates whether a simultaneous `(string, fret)` voicing is physically playable by a human left hand:
    - Computes real millimeter finger span along a 648mm guitar (or 864mm bass) neck.
    - Assigns Index(1), Middle(2), Ring(3), Pinky(4) (and 0 for open strings), supporting
      full E-shape / A-shape Index barres and adjacent-string mini-barres (e.g., Ring finger on 4/3/2).
    - Allows idiomatic J-Rock high-fret + open-string pedals (1-2 fretted notes + open strings).
    """
    scale_mm = BASS_SCALE_MM if role == "bass" else GUITAR_SCALE_MM
    max_reach_mm = 152.0 if role == "bass" else 134.0

    # Check string collisions first
    strings = [s for s, _ in voicing]
    if len(set(strings)) != len(strings):
        return {
            "playable": False,
            "is_barre": False,
            "span_frets": 99,
            "span_mm": 999.0,
            "anchor_fret": 0,
            "fingers": [],
            "reason": "string_collision",
        }

    fretted = sorted([(s, f) for s, f in voicing if f > 0], key=lambda x: (x[1], -x[0]))
    opens = [(s, f) for s, f in voicing if f == 0]

    if not fretted:
        return {
            "playable": True,
            "is_barre": False,
            "span_frets": 0,
            "span_mm": 0.0,
            "anchor_fret": 0,
            "fingers": [(s, 0, 0) for s, _ in opens],
            "reason": "open_strings",
        }

    f_min = min(f for _, f in fretted)
    f_max = max(f for _, f in fretted)
    span_frets = f_max - f_min
    span_mm = round(fret_center_mm(f_max, scale_mm) - fret_center_mm(f_min, scale_mm), 1)

    eff_max_span = high_fret_max_span if (f_min >= 12 and role != "bass") else max_fret_span
    if span_frets > eff_max_span or span_mm > max_reach_mm:
        return {
            "playable": False,
            "is_barre": False,
            "span_frets": span_frets,
            "span_mm": span_mm,
            "anchor_fret": f_min,
            "fingers": [],
            "reason": f"span_exceeded({span_frets}f/{span_mm}mm)",
        }

    # Open string + high fret check: allow 1-2 fretted notes + open pedal (classic J-Rock/Math-Rock),
    # reject complex >=3 fretted chord mixed with open strings when f_min >= 6
    if opens and len(fretted) >= 3 and f_min >= 6:
        return {
            "playable": False,
            "is_barre": False,
            "span_frets": span_frets,
            "span_mm": span_mm,
            "anchor_fret": f_min,
            "fingers": [],
            "reason": "complex_high_chord_with_open_strings",
        }

    # Group fretted notes by fret ascending to test 4-finger + barre feasibility
    by_fret: dict[int, list[int]] = defaultdict(list)
    for s, f in fretted:
        by_fret[f].append(s)

    fret_levels = sorted(by_fret.keys())
    fingers_out: list[tuple[int, int, int]] = [(s, 0, 0) for s, _ in opens]
    is_barre = False
    next_finger = 1

    # Check if lowest fret uses an Index (1) barre (>=2 strings at f_min)
    lowest_strings = sorted(by_fret[f_min])
    if len(lowest_strings) >= 2:
        # Valid index barre as long as no open string is trapped strictly between barred strings
        open_str_set = {s for s, _ in opens}
        trapped_open = any(lowest_strings[0] < os < lowest_strings[-1] for os in open_str_set)
        if not trapped_open and (len(fretted) > 4 or (lowest_strings[-1] - lowest_strings[0]) >= 2):
            is_barre = True
            for s in lowest_strings:
                fingers_out.append((s, f_min, 1))
            next_finger = 2
            fret_levels = fret_levels[1:]

    # Assign remaining fretted notes to fingers next_finger..4
    for fl in fret_levels:
        strs_at_f = sorted(by_fret[fl], reverse=True)  # lower-pitch strings get lower finger numbers naturally
        if len(strs_at_f) == 1:
            if next_finger > 4:
                return {
                    "playable": False,
                    "is_barre": is_barre,
                    "span_frets": span_frets,
                    "span_mm": span_mm,
                    "anchor_fret": f_min,
                    "fingers": [],
                    "reason": "exceeds_4_fingers",
                }
            # Natural finger spacing: skip a finger if fret jump from anchor is large and room allows
            fingers_out.append((strs_at_f[0], fl, next_finger))
            next_finger += 1
        else:
            # Multiple notes on same higher fret: either distinct fingers or adjacent-string mini-barre (e.g. A-shape!)
            remaining_notes = sum(len(by_fret[x]) for x in fret_levels[fret_levels.index(fl) :])
            is_contiguous = all(
                abs(a - b) == 1 for a, b in zip(sorted(strs_at_f), sorted(strs_at_f)[1:])
            )
            if remaining_notes <= (5 - next_finger):
                for s in strs_at_f:
                    fingers_out.append((s, fl, next_finger))
                    next_finger += 1
            elif is_contiguous and len(strs_at_f) <= 3 and next_finger <= 4:
                # Adjacent-string mini-barre with a single finger (e.g., Ring finger on strings 4-3-2)
                for s in strs_at_f:
                    fingers_out.append((s, fl, next_finger))
                next_finger += 1
            else:
                return {
                    "playable": False,
                    "is_barre": is_barre,
                    "span_frets": span_frets,
                    "span_mm": span_mm,
                    "anchor_fret": f_min,
                    "fingers": [],
                    "reason": "exceeds_4_fingers_no_valid_barre",
                }

    fingers_out.sort(key=lambda x: x[0])
    return {
        "playable": True,
        "is_barre": is_barre,
        "span_frets": span_frets,
        "span_mm": span_mm,
        "anchor_fret": f_min,
        "fingers": fingers_out,
        "reason": "barre_ok" if is_barre else "ok",
    }


def evaluate_hand_transition(
    prev_hand: dict,
    cur_hand: dict,
    dt_sec: float,
    role: str = "lead_guitar",
    is_same_string_slide: bool = False,
) -> dict:
    """
    Physical Millisecond Transition Feasibility Evaluator ("来不来得及换把"):
    Computes required palm travel time (mm / human_speed) + barre/chord finger reconfiguration time
    against the actual beat time gap `dt_sec`.
    """
    scale_mm = BASS_SCALE_MM if role == "bass" else GUITAR_SCALE_MM
    a_prev = int(prev_hand.get("anchor_fret", 0))
    a_cur = int(cur_hand.get("anchor_fret", 0))
    dt_ms = max(25.0, float(dt_sec) * 1000.0)

    if a_prev == 0 or a_cur == 0:
        travel_mm = 0.0
    else:
        travel_mm = abs(fret_center_mm(a_cur, scale_mm) - fret_center_mm(a_prev, scale_mm))

    # Max comfortable vs sprint palm shift speed (mm/s)
    # Within same 4-fret box (<75mm), finger reach handles it with minimal palm move.
    if is_same_string_slide:
        move_ms = travel_mm / 1600.0 * 1000.0
        reconfig_ms = 10.0
    else:
        effective_travel = max(0.0, travel_mm - 55.0)
        move_ms = (effective_travel / 1050.0) * 1000.0
        prev_barre = bool(prev_hand.get("is_barre", False))
        cur_barre = bool(cur_hand.get("is_barre", False))
        n_cur = sum(1 for _, f, _ in cur_hand.get("fingers", []) if f > 0)
        reconfig_ms = 15.0
        if cur_barre and not prev_barre:
            reconfig_ms += 55.0
        elif cur_barre and prev_barre and a_cur != a_prev:
            reconfig_ms += 30.0
        elif n_cur >= 3 and a_cur != a_prev:
            reconfig_ms += 35.0

    required_ms = round(move_ms + reconfig_ms, 1)
    ratio = round(required_ms / dt_ms, 2)
    feasible = ratio <= 1.05

    return {
        "feasible": feasible,
        "travel_mm": round(travel_mm, 1),
        "dt_ms": round(dt_ms, 1),
        "required_ms": required_ms,
        "load_ratio": ratio,
    }


def _find_zero_drop_voicings(
    events: list[NoteEvent],
    tuning: list[int],
    role: str = "lead_guitar",
    capo: int = 0,
    max_fret: int = 22,
    max_span: int = 4,
    high_fret_max_span: int = 5,
    max_candidates: int = 36,
) -> tuple[list[tuple[tuple[int, int], ...]], list[dict], bool]:
    """
    Generate physically playable 4-finger / barre voicings WITHOUT dropping ANY note!
    Returns (candidate_voicings, hand_evals, has_playable_solution).
    If truly no playable voicing exists (e.g., >6 strings or impossible spread), returns a single
    best-effort non-colliding fallback voicing with `has_playable_solution=False` so zero notes are
    silently deleted AND the caller reports an explicit unplayable diagnostic!
    """
    n_notes = len(events)
    if n_notes == 0:
        return [], [], True

    opts_lists = [_valid_positions(e.pitch, tuning, capo=capo, max_fret=max_fret) for e in events]
    if any(not o for o in opts_lists) or n_notes > len(tuning):
        # Pitch out of tuning range or more simultaneous notes than strings!
        fallback = tuple(
            (o[0] if o else (min(len(tuning), i + 1), max(0, events[i].pitch - (tuning[min(len(tuning) - 1, i)] + capo))))
            for i, o in enumerate(opts_lists)
        )
        return [fallback], [assign_fingers_to_voicing(fallback, role=role, max_fret_span=max_span, high_fret_max_span=high_fret_max_span)], False

    # Cap combinatorial search if 5-6 note chord has huge Cartesian product
    # For lead_guitar, prioritize strings 1-4 (even at higher frets up to 20+) over strings 5-6!
    if role == "lead_guitar":
        trimmed_opts = [sorted(o, key=lambda x: (x[0] >= 5, x[1] > 19, x[1]))[:4] for o in opts_lists]
    else:
        trimmed_opts = [sorted(o, key=lambda x: (x[1] > 15, x[1]))[:4] for o in opts_lists]

    playable_cands: list[tuple[float, tuple[tuple[int, int], ...], dict]] = []
    fallback_best: tuple[float, tuple[tuple[int, int], ...], dict] | None = None

    for combo in product(*trimmed_opts):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        he = assign_fingers_to_voicing(combo, role=role, max_fret_span=max_span, high_fret_max_span=high_fret_max_span)
        str_sorted = sorted(strings)
        string_gaps = sum(max(0, b - a - 1) for a, b in zip(str_sorted, str_sorted[1:]))
        fretted = [f for _, f in combo if f > 0]
        avg_fret = (sum(fretted) / len(fretted)) if fretted else 0.0

        if role == "lead_guitar":
            low_str_pen = sum(10.0 if s == 6 else (6.0 if s == 5 else 0.0) for s in strings)
            cost = he["span_mm"] * 0.06 + string_gaps * 1.8 + low_str_pen
        else:
            cost = he["span_mm"] * 0.06 + string_gaps * 1.8 + avg_fret * 0.12
        if he["is_barre"]:
            cost += 1.2 if n_notes <= 3 else -1.5  # reward standard 5-6 string barre chords!
        if n_notes == 2 and abs(events[1].pitch - events[0].pitch) == 12 and abs(strings[0] - strings[1]) == 2 and he["span_frets"] in (2, 3):
            cost -= 4.8  # J-Rock octave riff
        if n_notes in (2, 3) and (events[1].pitch - events[0].pitch) == 7 and string_gaps == 0 and he["span_frets"] <= 2:
            cost -= 4.2  # Power chord

        if he["playable"]:
            playable_cands.append((cost, combo, he))
        else:
            fb_cost = he["span_mm"] + string_gaps * 20.0
            if fallback_best is None or fb_cost < fallback_best[0]:
                fallback_best = (fb_cost, combo, he)

    if playable_cands:
        playable_cands.sort(key=lambda x: x[0])
        top = playable_cands[:max_candidates]
        return [c for _, c, _ in top], [h for _, _, h in top], True

    if fallback_best is not None:
        return [fallback_best[1]], [fallback_best[2]], False

    fallback = tuple((o[0] for o in opts_lists))
    return [fallback], [assign_fingers_to_voicing(fallback, role=role)], False


def solve_track_fingering(
    track: TrackScore,
    sections: list[SectionTechniqueHint] | None = None,
    preserve_all_notes: bool = True,
    bpm: float = 120.0,
    max_span: int = 4,
    high_fret_max_span: int = 5,
    key_map: list[KeySegment] | None = None,
    fallback_key_root: str = "C",
    fallback_mode: str = "major",
) -> tuple[TrackScore, dict]:
    """
    V0.9 CAGED 5-Box + Zero-Drop Biomechanical Fingering Solver (`band-tab-ai fingering`):
    - Preserves 100% of transcribed notes when `preserve_all_notes=True` (zero silent drops!).
    - Models left-hand state as `(voicing, caged_box)` so melodic lines lock cleanly inside
      canonical 4-fret CAGED position boxes (no gratuitous mid-phrase fret spikes like 10->17->10).
    - Models physical 648mm fret spacing (mm), 4-finger + barre assignment, and real millisecond
      hand-shift feasibility ("来不来得及换把").
    - Couples techniques tightly: locks `hammer_pull` & `shift/legato slide` onto the SAME string,
      and forbids open strings on bends & vibrato.
    - Returns `(solved_track, fingering_report)` with CAGED box usage summary, unplayable/too-fast
      beat diagnostics, and actionable tuning/capo suggestions.
    """
    if track.is_percussion or track.role in ("keyboard", "vocal") or not track.notes:
        return track, {
            "track": track.name,
            "zero_drop": True,
            "notes_in": len(track.notes),
            "notes_out": len(track.notes),
            "unplayable_voicings": [],
            "impossible_transitions": [],
            "tuning_suggestions": [],
            "caged_boxes_used": {},
            "in_box_transition_pct": 100.0,
        }

    if not preserve_all_notes:
        solved = solve_track_fretboard(track, sections)
        bio = audit_track_biomechanics(solved, bpm=bpm, max_span=max_span, high_fret_max_span=high_fret_max_span)
        bio["zero_drop"] = len(solved.notes) == len(track.notes)
        bio["notes_in"] = len(track.notes)
        bio["notes_out"] = len(solved.notes)
        bio["caged_boxes_used"] = {}
        bio["in_box_transition_pct"] = bio["position_box_stay_pct"]
        return solved, bio

    sections = sections or []
    tuning = track.tuning or (STANDARD_BASS_TUNING if track.role == "bass" else STANDARD_GUITAR_TUNING)
    capo = track.capo
    max_fret = 20 if track.role == "bass" else 22

    grouped: dict[tuple[int, float], list[NoteEvent]] = defaultdict(list)
    for n in track.notes:
        grouped[(n.bar or 1, round(n.beat_pos or 0.0, 4))].append(n)

    time_keys = sorted(grouped.keys())
    events_per_step: list[list[NoteEvent]] = []
    # Expanded DP states per step: (voicing, hand_eval, caged_box, box_fit_cost)
    expanded_per_step: list[list[tuple[tuple[tuple[int, int], ...], dict, dict, float]]] = []
    unplayable_steps: list[dict] = []

    box_cache: dict[tuple[str, str], list[dict]] = {}
    bass_boxes = _get_bass_position_boxes(max_fret=max_fret)

    for tk in time_keys:
        bar = tk[0]
        evs = sorted(grouped[tk], key=lambda x: x.pitch)
        cands, hands, ok = _find_zero_drop_voicings(
            evs,
            tuning=tuning,
            role=track.role,
            capo=capo,
            max_fret=max_fret,
            max_span=max_span,
            high_fret_max_span=high_fret_max_span,
        )
        if track.role == "bass":
            step_boxes = bass_boxes
        else:
            k_root, k_mode = key_for_bar(bar, key_map, fallback_key_root, fallback_mode)
            if (k_root, k_mode) not in box_cache:
                box_cache[(k_root, k_mode)] = get_caged_boxes(
                    key_root=k_root,
                    mode=k_mode,
                    tuning=tuning,
                    capo=capo,
                    max_fret=max_fret,
                )
            step_boxes = box_cache[(k_root, k_mode)]

        expanded: list[tuple[tuple[tuple[int, int], ...], dict, dict, float]] = []
        for voicing, he in zip(cands, hands):
            for box, fit_cost in _match_voicing_to_boxes(voicing, step_boxes):
                expanded.append((voicing, he, box, fit_cost))

        events_per_step.append(evs)
        expanded_per_step.append(expanded)
        if not ok:
            unplayable_steps.append({
                "bar": tk[0],
                "beat": round(tk[1] + 1.0, 2),
                "pitches": [e.pitch for e in evs],
                "reason": hands[0]["reason"] if hands else "no_solution",
                "suggestion": "Try half_step_down/drop_d tuning, add a Capo, or split chord across Lead & Rhythm tracks.",
            })

    n_steps = len(time_keys)
    dp: list[list[float]] = []
    backptr: list[list[int]] = []

    for t in range(n_steps):
        bar = time_keys[t][0]
        sec = _get_section_for_bar(bar, sections)
        style = (
            (sec.lead_style if track.role == "lead_guitar" else sec.rhythm_style)
            if sec
            else ("melody" if track.role == "lead_guitar" else "chord_strum")
        )
        cur_states = expanded_per_step[t]
        evs = events_per_step[t]

        cur_costs: list[float] = []
        cur_ptrs: list[int] = []

        if t > 0:
            prev_evs = events_per_step[t - 1]
            dt_sec = max(0.04, evs[0].start_sec - prev_evs[0].start_sec)
            if dt_sec <= 0.041:
                gap_b = max(0.125, (time_keys[t][0] - time_keys[t - 1][0]) * 4.0 + (time_keys[t][1] - time_keys[t - 1][1]))
                dt_sec = gap_b * (60.0 / max(40.0, bpm))
            prev_is_hopo = any(e.hammer_pull for e in prev_evs)
            prev_is_slide = any(e.slide and e.slide_type in ("shift", "legato") for e in prev_evs)
        else:
            dt_sec = 2.0
            prev_is_hopo = False
            prev_is_slide = False

        for voicing, he, cur_box, fit_cost in cur_states:
            emit_cost = (
                he["span_mm"] * 0.05
                + fit_cost
                + _section_style_and_technique_cost(voicing, evs, style, track.role)
            )
            if not he["playable"]:
                emit_cost += 40.0

            if t == 0:
                cur_costs.append(emit_cost)
                cur_ptrs.append(-1)
            else:
                best_val = float("inf")
                best_p = 0
                prev_states = expanded_per_step[t - 1]
                prev_dp = dp[t - 1]
                cur_strings = {s for s, _ in voicing}
                a_cur = int(he.get("anchor_fret", 0))

                for idx_p, (prev_v, prev_h, prev_box, _) in enumerate(prev_states):
                    same_str_single = (len(voicing) == 1 and len(prev_v) == 1 and voicing[0][0] == prev_v[0][0])
                    tr = evaluate_hand_transition(
                        prev_h,
                        he,
                        dt_sec=dt_sec,
                        role=track.role,
                        is_same_string_slide=bool(prev_is_slide and same_str_single),
                    )
                    trans_cost = 0.0 if tr["feasible"] else (tr["load_ratio"] - 1.0) * 36.0

                    a_prev = int(prev_h.get("anchor_fret", 0))
                    fret_jump = abs(a_cur - a_prev) if (a_prev > 0 and a_cur > 0) else 0
                    box_shift = abs(cur_box["lo"] - prev_box["lo"])
                    same_box = box_shift <= 1 and abs(cur_box["hi"] - prev_box["hi"]) <= 1

                    # 1. CAGED Position-Box Inertia: staying inside the same 4-fret box is virtually free!
                    if same_box:
                        trans_cost += fret_jump * 0.08
                    else:
                        speed_mult = 1.8 if dt_sec <= 0.30 else (1.3 if dt_sec <= 0.55 else 0.65)
                        trans_cost += speed_mult * (1.8 + box_shift * 0.65) + tr["travel_mm"] * 0.025

                    # 2. Explicit Large-Fret-Leap Guard (prevents ugly mid-phrase spikes like 10->17->10!)
                    if not (prev_is_slide and same_str_single) and a_prev > 0 and a_cur > 0:
                        if fret_jump >= 5 and dt_sec <= 0.55:
                            trans_cost += (fret_jump - 4) * 3.8
                        if fret_jump >= 7 and dt_sec <= 0.85:
                            trans_cost += (fret_jump - 6) * 4.0

                    # 3. Technique same-string hard coupling for Hammer-On / Pull-Off & Shift/Legato Slides
                    if prev_is_hopo and len(voicing) == 1 and len(prev_v) == 1:
                        fret_diff = abs(voicing[0][1] - prev_v[0][1])
                        if same_str_single and 1 <= fret_diff <= 5:
                            trans_cost -= 14.0
                        else:
                            trans_cost += 28.0
                    elif prev_is_slide and len(voicing) == 1 and len(prev_v) == 1:
                        if same_str_single:
                            trans_cost -= 12.0
                        else:
                            trans_cost += 24.0

                    # 4. Realistic String-Crossing Cost:
                    # Inside the SAME CAGED box, skipping 1 string (e.g. s3f5 <-> s1f8) is super natural!
                    prev_strings = {s for s, _ in prev_v}
                    if len(voicing) == 1 and len(prev_v) == 1:
                        str_jump = abs(voicing[0][0] - prev_v[0][0])
                        if str_jump == 0:
                            trans_cost -= 0.35 if dt_sec <= 0.30 else 0.15
                        elif str_jump == 2:
                            trans_cost += 0.35 if same_box else 0.75
                        elif str_jump >= 3:
                            trans_cost += (0.85 if same_box else 1.25) * (str_jump - 1)
                    elif dt_sec <= 0.35 and (cur_strings & prev_strings):
                        trans_cost -= 0.3

                    total = prev_dp[idx_p] + trans_cost + emit_cost
                    if total < best_val:
                        best_val = total
                        best_p = idx_p

                cur_costs.append(best_val)
                cur_ptrs.append(best_p)

        dp.append(cur_costs)
        backptr.append(cur_ptrs)

    # Backtrack optimal CAGED + Zero-Drop trajectory
    chosen_idx = [0] * n_steps
    if n_steps > 0:
        chosen_idx[-1] = int(min(range(len(dp[-1])), key=lambda i: dp[-1][i]))
        for t in range(n_steps - 1, 0, -1):
            chosen_idx[t - 1] = max(0, backptr[t][chosen_idx[t]])

    new_notes: list[NoteEvent] = []
    step_note_slices: list[list[NoteEvent]] = []
    box_counter: Counter[str] = Counter()
    chosen_boxes: list[dict] = []
    for t in range(n_steps):
        evs = events_per_step[t]
        voicing, _, chosen_box, _ = expanded_per_step[t][chosen_idx[t]]
        chosen_boxes.append(chosen_box)
        box_counter[chosen_box["label"]] += 1
        cur_slice: list[NoteEvent] = []
        for ev, (s, f) in zip(evs, voicing):
            ne = ev.model_copy()
            ne.string = s
            ne.fret = f
            if f == 0:
                ne.bend = False
                ne.bend_semitones = 0.0
                ne.bend_pre = False
                ne.vibrato = False
            cur_slice.append(ne)
        step_note_slices.append(cur_slice)

    # Post-solve physical validity sanitizer: clear H/P or shift/legato slide if the solved next note
    # ended up on a different string (or >5 frets away for H/P) — physically impossible on guitar!
    for t in range(n_steps):
        cur_slice = step_note_slices[t]
        nxt_slice = step_note_slices[t + 1] if t + 1 < n_steps else []
        for ne in cur_slice:
            if ne.hammer_pull:
                valid_hopo = (
                    len(cur_slice) == 1
                    and len(nxt_slice) == 1
                    and nxt_slice[0].string == ne.string
                    and 1 <= abs((nxt_slice[0].fret or 0) - (ne.fret or 0)) <= 5
                )
                if not valid_hopo:
                    ne.hammer_pull = False
            if ne.slide and ne.slide_type in ("shift", "legato"):
                valid_slide = (
                    len(cur_slice) == 1
                    and len(nxt_slice) == 1
                    and nxt_slice[0].string == ne.string
                    and nxt_slice[0].fret != ne.fret
                )
                if not valid_slide:
                    ne.slide = False
                    ne.slide_type = None
        new_notes.extend(cur_slice)

    in_box_trans = sum(
        1
        for a, b in zip(chosen_boxes, chosen_boxes[1:])
        if abs(a["lo"] - b["lo"]) <= 1 and abs(a["hi"] - b["hi"]) <= 1
    )
    in_box_pct = round(100.0 * in_box_trans / max(1, len(chosen_boxes) - 1), 1) if len(chosen_boxes) > 1 else 100.0

    out_track = track.model_copy()
    out_track.notes = new_notes

    report = audit_track_biomechanics(out_track, bpm=bpm, max_span=max_span, high_fret_max_span=high_fret_max_span)
    report["zero_drop"] = len(new_notes) == len(track.notes)
    report["notes_in"] = len(track.notes)
    report["notes_out"] = len(new_notes)
    report["caged_boxes_used"] = dict(box_counter.most_common(6))
    report["in_box_transition_pct"] = in_box_pct
    if unplayable_steps and track.role in ("lead_guitar", "rhythm_guitar"):
        rec_name, _ = detect_best_guitar_tuning(new_notes)
        rec_capo = suggest_best_capo(new_notes, tuning)
        report["tuning_suggestions"] = [f"recommended_tuning={rec_name}", f"recommended_capo={rec_capo}"]
    else:
        report["tuning_suggestions"] = []

    return out_track, report


def audit_track_biomechanics(
    track: TrackScore,
    bpm: float = 120.0,
    max_span: int = 4,
    high_fret_max_span: int = 5,
) -> dict:
    """
    Standalone Biomechanical Playability & Technique Auditor for ANY Guitar/Bass TrackScore
    (including handcrafted Agent fingerings!). Used directly by `band-tab-ai gate`.
    """
    if track.is_percussion or track.role in ("keyboard", "vocal") or not track.notes:
        return {
            "track": track.name,
            "role": track.role,
            "unplayable_voicing_count": 0,
            "unplayable_voicings": [],
            "impossible_transition_count": 0,
            "impossible_transitions": [],
            "technique_violation_count": 0,
            "technique_violations": [],
            "max_span_frets": 0,
            "max_span_mm": 0.0,
            "rapid_jump_gt6_pct": 0.0,
            "position_box_stay_pct": 100.0,
        }

    grouped: dict[tuple[int, float], list[NoteEvent]] = defaultdict(list)
    for n in track.notes:
        grouped[(n.bar or 1, round(n.beat_pos or 0.0, 4))].append(n)

    keys = sorted(grouped.keys())
    unplayable: list[dict] = []
    bad_transitions: list[dict] = []
    tech_violations: list[dict] = []

    max_sp_f = 0
    max_sp_mm = 0.0
    rapid_jumps = 0
    rapid_jump_events: list[dict] = []
    rapid_total = 0
    box_stays = 0
    box_total = 0

    prev_hand: dict | None = None
    prev_evs: list[NoteEvent] | None = None
    prev_tk: tuple[int, float] | None = None

    for tk in keys:
        evs = sorted(grouped[tk], key=lambda x: x.pitch)
        voicing = [(int(e.string or 1), int(e.fret or 0)) for e in evs]
        he = assign_fingers_to_voicing(voicing, role=track.role, max_fret_span=max_span, high_fret_max_span=high_fret_max_span)
        max_sp_f = max(max_sp_f, int(he["span_frets"]))
        max_sp_mm = max(max_sp_mm, float(he["span_mm"]))

        if not he["playable"]:
            unplayable.append({
                "bar": tk[0],
                "beat": round(tk[1] + 1.0, 2),
                "voicing": voicing,
                "reason": he["reason"],
            })

        # Technique physical validity checks on current beat
        for e in evs:
            if (e.fret or 0) == 0 and (e.bend or e.vibrato):
                tech_violations.append({
                    "bar": tk[0],
                    "beat": round(tk[1] + 1.0, 2),
                    "issue": "open_string_bend_or_vibrato",
                    "string": e.string,
                    "fret": e.fret,
                })

        if prev_hand is not None and prev_evs is not None and prev_tk is not None:
            gap_beats = max(0.125, (tk[0] - prev_tk[0]) * 4.0 + (tk[1] - prev_tk[1]))
            dt_sec = max(0.04, evs[0].start_sec - prev_evs[0].start_sec)
            if dt_sec <= 0.041:
                dt_sec = gap_beats * (60.0 / max(40.0, bpm))

            prev_slide = any(e.slide and e.slide_type in ("shift", "legato") for e in prev_evs)
            prev_hopo = any(e.hammer_pull for e in prev_evs)

            # Check same-string constraint for H/P and Shift/Legato Slides
            if prev_hopo and len(prev_evs) == 1 and len(evs) == 1:
                s_a, f_a = prev_evs[0].string, prev_evs[0].fret
                s_b, f_b = evs[0].string, evs[0].fret
                if s_a != s_b or abs((f_b or 0) - (f_a or 0)) > 5:
                    tech_violations.append({
                        "bar": prev_tk[0],
                        "beat": round(prev_tk[1] + 1.0, 2),
                        "issue": "hopo_not_same_string_or_too_wide",
                        "from": (s_a, f_a),
                        "to": (s_b, f_b),
                    })
            if prev_slide and len(prev_evs) == 1 and len(evs) == 1:
                if prev_evs[0].string != evs[0].string:
                    tech_violations.append({
                        "bar": prev_tk[0],
                        "beat": round(prev_tk[1] + 1.0, 2),
                        "issue": "slide_not_same_string",
                        "from": (prev_evs[0].string, prev_evs[0].fret),
                        "to": (evs[0].string, evs[0].fret),
                    })

            same_str_slide = bool(prev_slide and len(prev_evs) == 1 and len(evs) == 1 and prev_evs[0].string == evs[0].string)
            tr = evaluate_hand_transition(prev_hand, he, dt_sec=dt_sec, role=track.role, is_same_string_slide=same_str_slide)
            if not tr["feasible"]:
                bad_transitions.append({
                    "bar": tk[0],
                    "beat": round(tk[1] + 1.0, 2),
                    "from_anchor": prev_hand["anchor_fret"],
                    "to_anchor": he["anchor_fret"],
                    "from_fingers": prev_hand["fingers"],
                    "to_fingers": he["fingers"],
                    "travel_mm": tr["travel_mm"],
                    "dt_ms": tr["dt_ms"],
                    "required_ms": tr["required_ms"],
                    "load_ratio": tr["load_ratio"],
                })

            # Rapid jump (>6 frets within <=1 beat, excluding slides & open strings)
            a_p, a_c = prev_hand["anchor_fret"], he["anchor_fret"]
            if gap_beats <= 1.0 and a_p > 0 and a_c > 0 and not same_str_slide:
                rapid_total += 1
                if abs(a_c - a_p) > 6:
                    rapid_jumps += 1
                    rapid_jump_events.append({
                        "bar": tk[0],
                        "beat": round(tk[1] + 1.0, 2),
                        "from_fret": a_p,
                        "to_fret": a_c,
                        "jump_frets": abs(a_c - a_p),
                    })
            if gap_beats <= 0.75 and a_p > 0 and a_c > 0:
                box_total += 1
                if abs(a_c - a_p) <= 4:
                    box_stays += 1

        prev_hand = he
        prev_evs = evs
        prev_tk = tk

    return {
        "track": track.name,
        "role": track.role,
        "unplayable_voicing_count": len(unplayable),
        "unplayable_voicings": unplayable,
        "impossible_transition_count": len(bad_transitions),
        "impossible_transitions": bad_transitions,
        "technique_violation_count": len(tech_violations),
        "technique_violations": tech_violations,
        "max_span_frets": max_sp_f,
        "max_span_mm": round(max_sp_mm, 1),
        "rapid_jump_gt6_count": rapid_jumps,
        "rapid_jumps": rapid_jump_events,
        "rapid_jump_gt6_pct": round(100.0 * rapid_jumps / max(1, rapid_total), 2) if rapid_total else 0.0,
        "position_box_stay_pct": round(100.0 * box_stays / max(1, box_total), 1) if box_total else 100.0,
    }
