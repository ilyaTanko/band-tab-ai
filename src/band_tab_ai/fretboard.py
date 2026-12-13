from __future__ import annotations

import logging
from collections import defaultdict
from itertools import product

from .schema import (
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
    if track.is_percussion or track.role == "keyboard" or not track.notes:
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
        if center > 12:
            cost += (center - 12) * 1.6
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
        # Lead electric guitar prefers fretted notes in mid/upper neck boxes (frets 5..17), avoids sudden open strings
        if open_count > 0:
            cost += 3.8
        if 5 <= center <= 17:
            cost -= 1.5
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
    if track.is_percussion or track.role == "keyboard" or not track.notes:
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
