from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import guitarpro
from guitarpro import models as gp

from .schema import BandScore, NoteEvent

SLOT_TO_GP_DURATION: list[tuple[int, int, bool]] = [
    (16, 1, False),  # Whole
    (12, 2, True),   # Dotted half
    (8, 2, False),   # Half
    (6, 4, True),    # Dotted quarter
    (4, 4, False),   # Quarter
    (3, 8, True),    # Dotted 8th
    (2, 8, False),   # 8th
    (1, 16, False),  # 16th
]


def _split_slots_into_durations(n_slots: int) -> list[tuple[int, bool]]:
    res: list[tuple[int, bool]] = []
    rem = int(n_slots)
    while rem > 0:
        for slots, dur_val, dotted in SLOT_TO_GP_DURATION:
            if slots <= rem:
                res.append((dur_val, dotted))
                rem -= slots
                break
    return res


def _make_duration(dur_val: int, dotted: bool = False) -> gp.Duration:
    return gp.Duration(value=dur_val, isDotted=dotted)


def _build_bend_effect(semitones: float, release: bool) -> gp.BendEffect:
    # GP5 bend units: 100 = full step (2 semitones? Note: PyGuitarPro BendPoint value: 100 = 1 whole tone = 2 semitones, 50 = half step = 1 semitone!)
    # Wait: in Guitar Pro 5, 100 units = 1 full tone (2 semitones), 50 = half tone (1 semitone).
    # Our `semitones` field uses 0.5 = half-step (1 semitone) or 1.0 = full-step (2 semitones):
    val = 100 if semitones >= 0.85 else 50
    if release:
        return gp.BendEffect(
            type=gp.BendType.bendRelease,
            value=val,
            points=[
                gp.BendPoint(position=0, value=0),
                gp.BendPoint(position=4, value=val),
                gp.BendPoint(position=8, value=val),
                gp.BendPoint(position=12, value=0),
            ],
        )
    return gp.BendEffect(
        type=gp.BendType.bend,
        value=val,
        points=[
            gp.BendPoint(position=0, value=0),
            gp.BendPoint(position=6, value=val),
            gp.BendPoint(position=12, value=val),
        ],
    )


def _populate_measure_voice(
    voice: gp.Voice,
    bar_notes: list[NoteEvent],
    bar_slots: int,
    is_percussion: bool,
    is_keyboard: bool,
    tempo_change_bpm: int | None = None,
) -> None:
    """
    Fill a single GP5 Voice cleanly so beat durations sum to exact `bar_slots`
    (works for any meter: 2/4=8 slots, 3/4=12 slots, 4/4=16 slots, 5/4=20 slots),
    and attaches native GP5 effects (Bend, Slide, Vibrato, PalmMute, Brush Down/Up, TempoChange).
    """
    by_slot: dict[int, list[NoteEvent]] = defaultdict(list)
    for n in bar_notes:
        slot = int(round((n.beat_pos or 0.0) * 4))
        slot = max(0, min(bar_slots - 1, slot))
        by_slot[slot].append(n)

    def _apply_tempo_on_first_beat(beat: gp.Beat) -> None:
        nonlocal tempo_change_bpm
        if tempo_change_bpm is not None:
            beat.effect.mixTableChange = gp.MixTableChange(
                tempo=gp.MixTableItem(value=int(tempo_change_bpm), duration=0),
                hideTempo=False,
            )
            tempo_change_bpm = None

    if not by_slot:
        for dur_val, dotted in _split_slots_into_durations(bar_slots):
            b = gp.Beat(voice, duration=_make_duration(dur_val, dotted), status=gp.BeatStatus.rest)
            _apply_tempo_on_first_beat(b)
            voice.beats.append(b)
        return

    onset_slots = sorted(by_slot.keys())
    cursor = 0

    for idx, slot in enumerate(onset_slots):
        if slot > cursor:
            for dur_val, dotted in _split_slots_into_durations(slot - cursor):
                b = gp.Beat(voice, duration=_make_duration(dur_val, dotted), status=gp.BeatStatus.rest)
                _apply_tempo_on_first_beat(b)
                voice.beats.append(b)
            cursor = slot

        next_slot = onset_slots[idx + 1] if idx + 1 < len(onset_slots) else bar_slots
        avail = max(1, next_slot - slot)

        evs = by_slot[slot]
        if is_percussion:
            desired_slots = min(avail, 2)
        else:
            max_dur_beats = max((e.duration_beats or 0.25) for e in evs)
            desired_slots = max(1, min(avail, int(round(max_dur_beats * 4))))

        dur_parts = _split_slots_into_durations(desired_slots)
        for part_i, (dur_val, dotted) in enumerate(dur_parts):
            beat = gp.Beat(voice, duration=_make_duration(dur_val, dotted), status=gp.BeatStatus.normal)
            _apply_tempo_on_first_beat(beat)

            # Attach strumming / brush stroke direction on first part of multi-note guitar chords
            if part_i == 0 and not is_percussion and not is_keyboard:
                b_dirs = [e.brush_dir for e in evs if e.brush_dir in ("down", "up")]
                if b_dirs:
                    d_enum = gp.BeatStrokeDirection.down if b_dirs[0] == "down" else gp.BeatStrokeDirection.up
                    beat.effect.pickStroke = d_enum
                    if len(evs) >= 2:
                        beat.effect.stroke = gp.BeatStroke(direction=d_enum, value=32)

            used_strings: set[int] = set()
            for ev in evs:
                if is_percussion:
                    s_num = len(used_strings) + 1
                    if s_num > 6:
                        continue
                    used_strings.add(s_num)
                    note_val = int(ev.pitch)
                    note_type = gp.NoteType.normal
                elif is_keyboard:
                    open_pitches = [64, 59, 55, 50, 45, 40]
                    placed = None
                    for s_i, op in enumerate(open_pitches, start=1):
                        f = ev.pitch - op
                        if 0 <= f <= 30 and s_i not in used_strings:
                            placed = (s_i, f)
                            break
                    if not placed:
                        continue
                    s_num, note_val = placed
                    used_strings.add(s_num)
                    note_type = gp.NoteType.tie if part_i > 0 else gp.NoteType.normal
                else:
                    if ev.string is None or ev.fret is None:
                        continue
                    if ev.string in used_strings:
                        continue
                    used_strings.add(ev.string)
                    s_num = int(ev.string)
                    note_val = max(0, int(ev.fret))
                    note_type = gp.NoteType.tie if part_i > 0 else gp.NoteType.normal

                eff = gp.NoteEffect()
                if not is_percussion and not is_keyboard:
                    if ev.palm_mute:
                        eff.palmMute = True
                    if ev.let_ring:
                        eff.letRing = True
                    if ev.dead_note:
                        note_type = gp.NoteType.dead
                    if part_i == 0:
                        if ev.bend and ev.bend_semitones > 0:
                            eff.bend = _build_bend_effect(ev.bend_semitones, ev.bend_release)
                        if ev.vibrato:
                            eff.vibrato = True
                        if ev.slide and ev.slide_type:
                            slide_map = {
                                "shift": gp.SlideType.shiftSlideTo,
                                "legato": gp.SlideType.legatoSlideTo,
                                "into_below": gp.SlideType.intoFromBelow,
                                "into_above": gp.SlideType.intoFromAbove,
                            }
                            st = slide_map.get(ev.slide_type)
                            if st is not None:
                                eff.slides = [st]

                beat.notes.append(
                    gp.Note(
                        beat,
                        value=note_val,
                        velocity=max(30, min(127, int(ev.velocity))),
                        string=s_num,
                        type=note_type,
                        effect=eff,
                    )
                )
            if beat.notes:
                voice.beats.append(beat)
            else:
                b_rest = gp.Beat(voice, duration=_make_duration(dur_val, dotted), status=gp.BeatStatus.rest)
                voice.beats.append(b_rest)

        cursor += desired_slots

        if cursor < next_slot:
            for dur_val, dotted in _split_slots_into_durations(next_slot - cursor):
                voice.beats.append(
                    gp.Beat(voice, duration=_make_duration(dur_val, dotted), status=gp.BeatStatus.rest)
                )
            cursor = next_slot


def write_band_gp5(band_score: BandScore, out_path: str | Path) -> Path:
    """Compile a BandScore into a valid Guitar Pro 5 (.gp5) with variable time signatures, tempo changes & full guitar FX."""
    out_file = Path(out_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    song = gp.Song()
    song.title = band_score.title
    song.artist = band_score.artist
    base_tempo = max(40, min(300, int(round(band_score.grid.bpm))))
    song.tempo = base_tempo

    bars_meta = band_score.grid.bars
    total_bars = len(bars_meta) if bars_meta else max(1, band_score.grid.total_bars)

    marker_by_bar: dict[int, str] = {}
    for sec in band_score.sections:
        # GP5 strings use ASCII-safe labels so TuxGuitar never garbles CJK markers
        marker_by_bar[sec.start_bar] = sec.label.encode("ascii", "ignore").decode("ascii").strip() or "Section"

    # Build MeasureHeaders with per-bar variable time signature (e.g. 2/4, 3/4, 4/4)
    song.measureHeaders = []
    bar_slots_list: list[int] = []
    tempo_changes_by_bar: dict[int, int] = {}
    last_tempo = base_tempo

    for bar_idx in range(1, total_bars + 1):
        if bars_meta and bar_idx <= len(bars_meta):
            bm = bars_meta[bar_idx - 1]
            ts_num, ts_den = bm.time_sig_num, bm.time_sig_den
            cur_tempo = max(40, min(300, int(round(bm.bpm))))
        else:
            ts_num, ts_den = band_score.grid.time_signature_num, band_score.grid.time_signature_den
            cur_tempo = base_tempo

        if bar_idx > 1 and abs(cur_tempo - last_tempo) >= 4:
            tempo_changes_by_bar[bar_idx] = cur_tempo
            last_tempo = cur_tempo

        bar_slots_list.append(int(round(ts_num * (16 / ts_den))))

        mh = gp.MeasureHeader(
            number=bar_idx,
            timeSignature=gp.TimeSignature(numerator=ts_num, denominator=gp.Duration(value=ts_den)),
        )
        if bar_idx in marker_by_bar:
            mh.marker = gp.Marker(title=marker_by_bar[bar_idx], color=gp.Color(220, 70, 70))
        song.measureHeaders.append(mh)

    song.tracks = []
    next_non_perc_channel = 0

    for t_idx, ts in enumerate(band_score.tracks, start=1):
        if ts.is_percussion:
            ch_idx = 9
        else:
            if next_non_perc_channel == 9:
                next_non_perc_channel = 10
            ch_idx = next_non_perc_channel
            next_non_perc_channel += 1

        midi_channel = gp.MidiChannel(
            channel=ch_idx,
            effectChannel=ch_idx,
            instrument=int(ts.midi_program),
            volume=13,
            balance=max(0, min(16, int(ts.pan))),
        )

        if ts.is_percussion:
            gp_strings = [gp.GuitarString(number=i, value=0) for i in range(1, 7)]
        else:
            gp_strings = [gp.GuitarString(number=i, value=p) for i, p in enumerate(ts.tuning, start=1)]

        track = gp.Track(
            song,
            number=t_idx,
            name=ts.name,
            strings=gp_strings,
            channel=midi_channel,
            offset=int(ts.capo),
            isPercussionTrack=bool(ts.is_percussion),
        )

        notes_by_bar: dict[int, list[NoteEvent]] = defaultdict(list)
        for n in ts.notes:
            if n.bar is not None and 1 <= n.bar <= total_bars:
                notes_by_bar[n.bar].append(n)

        track.measures = []
        for bar_i, mh in enumerate(song.measureHeaders):
            measure = gp.Measure(track, mh)
            voice0 = measure.voices[0]
            voice0.beats = []
            # Write tempo change on Track 1 (standard GP5 master tempo carrier)
            tc = tempo_changes_by_bar.get(mh.number) if t_idx == 1 else None
            _populate_measure_voice(
                voice0,
                notes_by_bar.get(mh.number, []),
                bar_slots=bar_slots_list[bar_i],
                is_percussion=ts.is_percussion,
                is_keyboard=(ts.role == "keyboard"),
                tempo_change_bpm=tc,
            )
            if len(measure.voices) > 1:
                measure.voices[1].beats = []
            track.measures.append(measure)

        song.tracks.append(track)

    guitarpro.write(song, str(out_file), version=(5, 1, 0), encoding="utf-8")
    return out_file
