from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from .schema import BandScore, NoteEvent, TrackScore

# 16th-note slots -> (GPIF NoteValue, is_dotted)
SLOT_TO_GPIF_RHYTHM: list[tuple[int, str, bool]] = [
    (16, "Whole", False),
    (12, "Half", True),
    (8, "Half", False),
    (6, "Quarter", True),
    (4, "Quarter", False),
    (3, "Eighth", True),
    (2, "Eighth", False),
    (1, "16th", False),
]

PITCH_STEPS = [
    ("C", ""), ("C", "#"), ("D", ""), ("D", "#"), ("E", ""), ("F", ""),
    ("F", "#"), ("G", ""), ("G", "#"), ("A", ""), ("A", "#"), ("B", ""),
]


def _midi_to_pitch_xml(midi_num: int, octave_shift: int = 0) -> str:
    m = max(0, min(127, int(midi_num)))
    step, acc = PITCH_STEPS[m % 12]
    octave = (m // 12) - 1 + octave_shift
    acc_xml = f"<Accidental>{acc}</Accidental>" if acc else "<Accidental />"
    return f"<Pitch><Step>{step}</Step>{acc_xml}<Octave>{octave}</Octave></Pitch>"


def _split_slots(n_slots: int) -> list[tuple[str, bool]]:
    res: list[tuple[str, bool]] = []
    rem = int(n_slots)
    while rem > 0:
        for slots, nv, dotted in SLOT_TO_GPIF_RHYTHM:
            if slots <= rem:
                res.append((nv, dotted))
                rem -= slots
                break
    return res


def _drum_instrument_set_xml() -> str:
    """Minimal standard GM Drumkit InstrumentSet for GP7/8 & TuxGuitar."""
    items = [
        ("Kick", "kick", 0, 36, "noteheadBlack"),
        ("Snare", "snare", 3, 38, "noteheadBlack"),
        ("Side Stick", "snare", 3, 37, "noteheadXBlack"),
        ("Closed Hi-Hat", "hiHat", -1, 42, "noteheadXBlack"),
        ("Pedal Hi-Hat", "hiHat", 9, 44, "noteheadXBlack"),
        ("Open Hi-Hat", "hiHat", -1, 46, "noteheadCircleX"),
        ("Low Floor Tom", "tom", 6, 41, "noteheadBlack"),
        ("High Floor Tom", "tom", 5, 43, "noteheadBlack"),
        ("Low Tom", "tom", 4, 45, "noteheadBlack"),
        ("Low-Mid Tom", "tom", 2, 47, "noteheadBlack"),
        ("Hi-Mid Tom", "tom", 1, 48, "noteheadBlack"),
        ("High Tom", "tom", 0, 50, "noteheadBlack"),
        ("Crash 1", "cymbal", -2, 49, "noteheadXBlack"),
        ("Crash 2", "cymbal", -3, 57, "noteheadXBlack"),
        ("Ride 1", "cymbal", 0, 51, "noteheadXBlack"),
        ("Ride Bell", "cymbal", 0, 53, "noteheadDiamondBlack"),
        ("China", "cymbal", -2, 52, "noteheadXBlack"),
    ]
    elem_xmls = []
    for name, etype, line, midi_n, nh in items:
        elem_xmls.append(
            f"""<Element>
<Name>{name}</Name>
<Type>{etype}</Type>
<SoundbankName />
<Articulations>
<Articulation>
<Name>{name}</Name>
<StaffLine>{line}</StaffLine>
<Noteheads>{nh} {nh} {nh}</Noteheads>
<TechniquePlacement>outside</TechniquePlacement>
<TechniqueSymbol />
<InputMidiNumbers>{midi_n}</InputMidiNumbers>
<OutputRSESound />
<OutputMidiNumber>{midi_n}</OutputMidiNumber>
</Articulation>
</Articulations>
</Element>"""
        )
    return (
        "<InstrumentSet><Name>Drums</Name><Type>drumKit</Type><LineCount>5</LineCount><Elements>"
        + "\n".join(elem_xmls)
        + "</Elements></InstrumentSet>"
    )


def _pitched_instrument_set_xml(role: str) -> str:
    if role == "bass":
        name, itype = "Electric Bass", "electricBass"
    elif role == "keyboard":
        name, itype = "Acoustic Piano", "acousticPiano"
    else:
        name, itype = "Electric Guitar", "electricGuitar"
    return f"""<InstrumentSet>
<Name>{name}</Name>
<Type>{itype}</Type>
<LineCount>5</LineCount>
<Elements>
<Element>
<Name>Pitched</Name>
<Type>pitched</Type>
<SoundbankName />
<Articulations>
<Articulation>
<Name />
<StaffLine>0</StaffLine>
<Noteheads>noteheadBlack noteheadHalf noteheadWhole</Noteheads>
<TechniquePlacement>outside</TechniquePlacement>
<TechniqueSymbol />
<InputMidiNumbers />
<OutputRSESound />
<OutputMidiNumber>0</OutputMidiNumber>
</Articulation>
</Articulations>
</Element>
</Elements>
</InstrumentSet>"""


def _build_track_xml(t_idx: int, ts: TrackScore, primary_ch: int, secondary_ch: int) -> str:
    safe_name = escape(ts.name)
    short_map = {
        "lead_guitar": "ld.gt.",
        "rhythm_guitar": "ry.gt.",
        "bass": "el.bs.",
        "drums": "drm.",
        "keyboard": "pno.",
    }
    color_map = {
        "lead_guitar": "224 92 78",
        "rhythm_guitar": "235 152 78",
        "bass": "74 144 217",
        "drums": "140 140 155",
        "keyboard": "106 184 128",
    }
    icon_map = {
        "lead_guitar": 5,
        "rhythm_guitar": 4,
        "bass": 6,
        "drums": 18,
        "keyboard": 1,
    }
    short_name = short_map.get(ts.role, "tr.")
    color = color_map.get(ts.role, "200 120 100")
    icon_id = icon_map.get(ts.role, 4)

    # GPIF Tuning/Pitches is LOWEST string -> HIGHEST string!
    # Our TrackScore.tuning is HIGHEST -> LOWEST (GP5 order), so reverse it!
    if ts.is_percussion:
        pitches_str = "0 0 0 0 0 0"
        inst_label = "Undefined"
        playing_style = "Default"
        transpose_oct = 0
        inst_set_xml = _drum_instrument_set_xml()
        sound_path = "Drums/Drums/Drumkit"
        bitset = "000000"
    elif ts.role == "bass":
        low_to_high = list(reversed(ts.tuning))
        pitches_str = " ".join(str(p) for p in low_to_high)
        inst_label = "Bass"
        playing_style = "StringedFinger"
        transpose_oct = -1
        inst_set_xml = _pitched_instrument_set_xml(ts.role)
        sound_path = "Stringed/Basses/Clean Bass"
        bitset = "0" * len(low_to_high)
    elif ts.role == "keyboard":
        pitches_str = "40 45 50 55 59 64"
        inst_label = "Guitar"
        playing_style = "Default"
        transpose_oct = 0
        inst_set_xml = _pitched_instrument_set_xml(ts.role)
        sound_path = "Orchestra/Keyboard/Acoustic Piano"
        bitset = "000000"
    else:
        low_to_high = list(reversed(ts.tuning))
        pitches_str = " ".join(str(p) for p in low_to_high)
        inst_label = "Guitar"
        playing_style = "StringedPick"
        transpose_oct = -1
        inst_set_xml = _pitched_instrument_set_xml(ts.role)
        sound_path = "Stringed/Electric Guitars/Overdrive Guitar" if ts.role == "lead_guitar" else "Stringed/Electric Guitars/Distortion Guitar"
        bitset = "0" * len(low_to_high)

    # Pan 0..16 -> 0.0..1.0
    pan_f = round(max(0.0, min(1.0, ts.pan / 16.0)), 2)

    return f"""<Track id="{t_idx}">
<Name>{safe_name}</Name>
<ShortName>{short_name}</ShortName>
<Color>{color}</Color>
<SystemsDefautLayout>4</SystemsDefautLayout>
<AutoBrush />
<PalmMute>0.3</PalmMute>
<AutoAccentuation>0.2</AutoAccentuation>
<PlayingStyle>{playing_style}</PlayingStyle>
<IconId>{icon_id}</IconId>
{inst_set_xml}
<Transpose>
<Chromatic>0</Chromatic>
<Octave>{transpose_oct}</Octave>
</Transpose>
<RSE>
<ChannelStrip version="E56">
<Parameters>0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0 0.5 {pan_f} 0.78 0.5 0.5 0.5</Parameters>
</ChannelStrip>
</RSE>
<ForcedSound>-1</ForcedSound>
<Sounds>
<Sound>
<Name>{safe_name}</Name>
<Label>{safe_name}</Label>
<Path>{sound_path}</Path>
<Role>Factory</Role>
<MIDI>
<LSB>0</LSB>
<MSB>0</MSB>
<Program>{int(ts.midi_program)}</Program>
</MIDI>
</Sound>
</Sounds>
<MidiConnection>
<Port>0</Port>
<PrimaryChannel>{primary_ch}</PrimaryChannel>
<SecondaryChannel>{secondary_ch}</SecondaryChannel>
<ForeOneChannelPerString>false</ForeOneChannelPerString>
</MidiConnection>
<PlaybackState>Default</PlaybackState>
<AudioEngineState>MIDI</AudioEngineState>
<Staves>
<Staff>
<Properties>
<Property name="CapoFret"><Fret>{int(ts.capo)}</Fret></Property>
<Property name="FretCount"><Number>24</Number></Property>
<Property name="PartialCapoFret"><Fret>0</Fret></Property>
<Property name="PartialCapoStringFlags"><Bitset>{bitset}</Bitset></Property>
<Property name="Tuning">
<Pitches>{pitches_str}</Pitches>
<Flat />
<Instrument>{inst_label}</Instrument>
<Label />
<LabelVisible>true</LabelVisible>
</Property>
<Property name="ChordCollection"><Items /></Property>
<Property name="ChordWorkingSet"><Items /></Property>
<Property name="DiagramCollection"><Items /></Property>
<Property name="DiagramWorkingSet"><Items /></Property>
</Properties>
</Staff>
</Staves>
</Track>"""


def write_band_gp(band_score: BandScore, out_path: str | Path) -> Path:
    """
    Compile BandScore into a native Guitar Pro 7/8 (.gp) file (ZIP + UTF-8 Content/score.gpif).
    100% UTF-8 native (Chinese/Japanese titles & section markers never garble!),
    fully compatible with TuxGuitar 1.6+ and Guitar Pro 7/8.
    """
    out_file = Path(out_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    bars_meta = band_score.grid.bars
    total_bars = len(bars_meta) if bars_meta else max(1, band_score.grid.total_bars)
    base_tempo = max(40, min(300, int(round(band_score.grid.bpm))))

    # Build Rhythm table dynamically
    rhythm_map: dict[tuple[str, bool], int] = {}
    rhythm_xmls: list[str] = []

    def get_rhythm_id(note_val: str, dotted: bool) -> int:
        key = (note_val, dotted)
        if key not in rhythm_map:
            rid = len(rhythm_xmls)
            rhythm_map[key] = rid
            dot_xml = '<AugmentationDot count="1" />' if dotted else ""
            rhythm_xmls.append(f'<Rhythm id="{rid}"><NoteValue>{note_val}</NoteValue>{dot_xml}</Rhythm>')
        return rhythm_map[key]

    # Build Tempo Automations
    tempo_autos: list[str] = [
        f"""<Automation>
<Type>Tempo</Type>
<Linear>false</Linear>
<Bar>0</Bar>
<Position>0</Position>
<Visible>true</Visible>
<Value>{base_tempo} 2</Value>
</Automation>"""
    ]
    bar_slots_list: list[int] = []
    bar_ts_list: list[tuple[int, int]] = []
    last_tempo = base_tempo

    for bar_idx in range(1, total_bars + 1):
        if bars_meta and bar_idx <= len(bars_meta):
            bm = bars_meta[bar_idx - 1]
            ts_num, ts_den = bm.time_sig_num, bm.time_sig_den
            cur_tempo = max(40, min(300, int(round(bm.bpm))))
        else:
            ts_num, ts_den = band_score.grid.time_signature_num, band_score.grid.time_signature_den
            cur_tempo = base_tempo

        bar_ts_list.append((ts_num, ts_den))
        bar_slots_list.append(int(round(ts_num * (16 / ts_den))))

        if bar_idx > 1 and abs(cur_tempo - last_tempo) >= 4:
            tempo_autos.append(
                f"""<Automation>
<Type>Tempo</Type>
<Linear>false</Linear>
<Bar>{bar_idx - 1}</Bar>
<Position>0</Position>
<Visible>true</Visible>
<Value>{cur_tempo} 2</Value>
</Automation>"""
            )
            last_tempo = cur_tempo

    # Build Tracks XML
    tracks_xml: list[str] = []
    next_ch = 0
    for t_idx, ts in enumerate(band_score.tracks):
        if ts.is_percussion:
            p_ch, s_ch = 9, 9
        else:
            if next_ch == 9:
                next_ch = 10
            p_ch = next_ch
            s_ch = next_ch + 1 if next_ch + 1 != 9 else 10
            next_ch = s_ch + 1
            if next_ch >= 16:
                next_ch = 14
                s_ch = 15
        tracks_xml.append(_build_track_xml(t_idx, ts, p_ch, s_ch))

    # Index notes per track & bar
    track_bar_notes: list[dict[int, list[NoteEvent]]] = []
    for ts in band_score.tracks:
        by_b: dict[int, list[NoteEvent]] = defaultdict(list)
        for n in ts.notes:
            if n.bar is not None and 1 <= n.bar <= total_bars:
                by_b[n.bar].append(n)
        track_bar_notes.append(by_b)

    # Section labels by bar (UTF-8 Chinese/English cleanly supported!)
    section_by_bar: dict[int, str] = {}
    for sec in band_score.sections:
        label = sec.label
        if sec.notes_summary:
            label = f"{sec.label} - {sec.notes_summary}"
        section_by_bar[sec.start_bar] = label

    master_bars_xml: list[str] = []
    bars_xml: list[str] = []
    voices_xml: list[str] = []
    beats_xml: list[str] = []
    notes_xml: list[str] = []

    next_bar_id = 0
    next_voice_id = 0
    next_beat_id = 0
    next_note_id = 0

    def emit_note(
        ev: NoteEvent,
        ts: TrackScore,
        is_tie_dest: bool,
        is_tie_orig: bool,
        part_i: int,
    ) -> int:
        nonlocal next_note_id
        nid = next_note_id
        next_note_id += 1

        props: list[str] = []
        extras: list[str] = []

        if is_tie_orig or is_tie_dest:
            extras.append(
                f'<Tie origin="{"true" if is_tie_orig else "false"}" destination="{"true" if is_tie_dest else "false"}" />'
            )

        if ts.is_percussion:
            props.append(f'<Property name="Midi"><Number>{int(ev.pitch)}</Number></Property>')
        elif ts.role == "keyboard":
            props.append(f'<Property name="ConcertPitch">{_midi_to_pitch_xml(ev.pitch, 0)}</Property>')
            props.append(f'<Property name="TransposedPitch">{_midi_to_pitch_xml(ev.pitch, 0)}</Property>')
            props.append(f'<Property name="Midi"><Number>{int(ev.pitch)}</Number></Property>')
        else:
            # Convert GP5 string (1=highest..N=lowest) -> GPIF string (0=lowest..N-1=highest)
            n_strings = len(ts.tuning)
            gpif_str = max(0, min(n_strings - 1, n_strings - int(ev.string or 1)))
            fret_val = max(0, int(ev.fret or 0))
            props.append(f'<Property name="ConcertPitch">{_midi_to_pitch_xml(ev.pitch, 0)}</Property>')
            props.append(f'<Property name="TransposedPitch">{_midi_to_pitch_xml(ev.pitch, 1)}</Property>')
            props.append(f'<Property name="Midi"><Number>{int(ev.pitch)}</Number></Property>')
            props.append(f'<Property name="String"><String>{gpif_str}</String></Property>')
            props.append(f'<Property name="Fret"><Fret>{fret_val}</Fret></Property>')

            if ev.palm_mute:
                props.append('<Property name="PalmMuted"><Enable /></Property>')
            if ev.dead_note:
                extras.append("<AntiAccent>Normal</AntiAccent>")
                props.append('<Property name="Muted"><Enable /></Property>')
            if ev.let_ring:
                extras.append("<LetRing />")
            if part_i == 0:
                if ev.vibrato:
                    extras.append("<Vibrato>Slight</Vibrato>")
                if ev.bend and ev.bend_semitones > 0:
                    dest_val = 100 if ev.bend_semitones >= 0.85 else 50
                    props.append('<Property name="Bended"><Enable /></Property>')
                    props.append('<Property name="BendOriginOffset"><Float>0</Float></Property>')
                    props.append('<Property name="BendOriginValue"><Float>0</Float></Property>')
                    if ev.bend_release:
                        props.append('<Property name="BendMiddleOffset1"><Float>33</Float></Property>')
                        props.append('<Property name="BendMiddleOffset2"><Float>66</Float></Property>')
                        props.append(f'<Property name="BendMiddleValue"><Float>{dest_val}</Float></Property>')
                        props.append('<Property name="BendDestinationOffset"><Float>100</Float></Property>')
                        props.append('<Property name="BendDestinationValue"><Float>0</Float></Property>')
                    else:
                        props.append('<Property name="BendMiddleOffset1"><Float>50</Float></Property>')
                        props.append('<Property name="BendMiddleOffset2"><Float>50</Float></Property>')
                        props.append(f'<Property name="BendMiddleValue"><Float>{dest_val}</Float></Property>')
                        props.append('<Property name="BendDestinationOffset"><Float>100</Float></Property>')
                        props.append(f'<Property name="BendDestinationValue"><Float>{dest_val}</Float></Property>')
                if ev.slide and ev.slide_type:
                    flag_map = {"shift": 1, "legato": 2, "into_below": 16, "into_above": 32}
                    fl = flag_map.get(ev.slide_type, 1)
                    props.append(f'<Property name="Slide"><Flags>{fl}</Flags></Property>')

        extra_str = "\n".join(extras)
        props_str = "\n".join(props)
        notes_xml.append(
            f"""<Note id="{nid}">
<InstrumentArticulation>0</InstrumentArticulation>
{extra_str}
<Properties>
{props_str}
</Properties>
</Note>"""
        )
        return nid

    def emit_rest_beats(n_slots: int) -> list[int]:
        nonlocal next_beat_id
        ids: list[int] = []
        for nv, dotted in _split_slots(n_slots):
            rid = get_rhythm_id(nv, dotted)
            bid = next_beat_id
            next_beat_id += 1
            beats_xml.append(f'<Beat id="{bid}"><Dynamic>MF</Dynamic><Rhythm ref="{rid}" /></Beat>')
            ids.append(bid)
        return ids

    # Build every bar across all tracks
    for bar_i in range(total_bars):
        bar_num = bar_i + 1
        ts_num, ts_den = bar_ts_list[bar_i]
        bar_slots = bar_slots_list[bar_i]
        bar_ids_for_mb: list[str] = []

        for t_idx, ts in enumerate(band_score.tracks):
            bar_id = next_bar_id
            next_bar_id += 1
            bar_ids_for_mb.append(str(bar_id))

            voice_id = next_voice_id
            next_voice_id += 1

            bar_notes = track_bar_notes[t_idx].get(bar_num, [])
            by_slot: dict[int, list[NoteEvent]] = defaultdict(list)
            for n in bar_notes:
                slot = int(round((n.beat_pos or 0.0) * 4))
                slot = max(0, min(bar_slots - 1, slot))
                by_slot[slot].append(n)

            voice_beat_ids: list[int] = []
            if not by_slot:
                voice_beat_ids.extend(emit_rest_beats(bar_slots))
            else:
                onset_slots = sorted(by_slot.keys())
                cursor = 0
                for idx_s, slot in enumerate(onset_slots):
                    if slot > cursor:
                        voice_beat_ids.extend(emit_rest_beats(slot - cursor))
                        cursor = slot

                    next_slot = onset_slots[idx_s + 1] if idx_s + 1 < len(onset_slots) else bar_slots
                    avail = max(1, next_slot - slot)
                    evs = by_slot[slot]

                    if ts.is_percussion:
                        desired_slots = min(avail, 2)
                    else:
                        max_dur_beats = max((e.duration_beats or 0.5) for e in evs)
                        desired_slots = max(1, min(avail, int(round(max_dur_beats * 4))))
                        # Legato gap-closing: if tiny <= 2-slot (eighth) rest separates continuous notes,
                        # extend note cleanly to next onset so the score stays readable without micro-rest clutter!
                        if (avail - desired_slots) <= 2 and desired_slots >= 2:
                            desired_slots = avail

                    parts = _split_slots(desired_slots)
                    for part_i, (nv, dotted) in enumerate(parts):
                        rid = get_rhythm_id(nv, dotted)
                        bid = next_beat_id
                        next_beat_id += 1

                        is_tie_dest = part_i > 0
                        is_tie_orig = part_i < len(parts) - 1

                        note_ids: list[str] = []
                        used_strings: set[int] = set()
                        for ev in evs:
                            if not ts.is_percussion and ts.role != "keyboard":
                                if ev.string is None or ev.fret is None or ev.string in used_strings:
                                    continue
                                used_strings.add(ev.string)
                            note_ids.append(str(emit_note(ev, ts, is_tie_dest, is_tie_orig, part_i)))

                        b_props: list[str] = []
                        if part_i == 0 and not ts.is_percussion and ts.role != "keyboard":
                            b_dirs = [e.brush_dir for e in evs if e.brush_dir in ("down", "up")]
                            if b_dirs and len(note_ids) >= 2:
                                d_str = "Down" if b_dirs[0] == "down" else "Up"
                                b_props.append(f'<Property name="Brush"><Direction>{d_str}</Direction></Property>')

                        notes_tag = f"<Notes>{' '.join(note_ids)}</Notes>" if note_ids else ""
                        bprops_tag = f"<Properties>{''.join(b_props)}</Properties>" if b_props else ""
                        beats_xml.append(
                            f'<Beat id="{bid}"><Dynamic>MF</Dynamic><Rhythm ref="{rid}" />{notes_tag}{bprops_tag}</Beat>'
                        )
                        voice_beat_ids.append(bid)

                    cursor += desired_slots
                    if cursor < next_slot:
                        voice_beat_ids.extend(emit_rest_beats(next_slot - cursor))
                        cursor = next_slot

            voices_xml.append(f'<Voice id="{voice_id}"><Beats>{" ".join(str(x) for x in voice_beat_ids)}</Beats></Voice>')
            clef = "Neutral" if ts.is_percussion else ("F4" if ts.role == "bass" else "G2")
            bars_xml.append(f'<Bar id="{bar_id}"><Clef>{clef}</Clef><Voices>{voice_id} -1 -1 -1</Voices></Bar>')

        sec_xml = ""
        if bar_num in section_by_bar:
            sec_xml = f"<Section><Letter /><Text>{escape(section_by_bar[bar_num])}</Text></Section>"
        master_bars_xml.append(
            f"""<MasterBar>
<Key><AccidentalCount>0</AccidentalCount><Mode>Major</Mode><TransposeAs>Sharps</TransposeAs></Key>
<Time>{ts_num}/{ts_den}</Time>
{sec_xml}
<Bars>{" ".join(bar_ids_for_mb)}</Bars>
</MasterBar>"""
        )

    track_id_list = " ".join(str(i) for i in range(len(band_score.tracks)))
    gpif_xml = f"""<?xml version="1.0" encoding="utf-8"?>
<GPIF>
<GPVersion>7.0.0</GPVersion>
<GPRevision required="12021" recommended="12023">12023</GPRevision>
<Encoding><EncodingDescription>GP7</EncodingDescription></Encoding>
<Score>
<Title>{escape(band_score.title)}</Title>
<SubTitle />
<Artist>{escape(band_score.artist)}</Artist>
<Album />
<Words />
<Music />
<WordsAndMusic />
<Copyright />
<Tabber>Band Tab AI V4</Tabber>
<Instructions />
<Notices />
</Score>
<MasterTrack>
<Tracks>{track_id_list}</Tracks>
<Automations>
{"".join(tempo_autos)}
</Automations>
</MasterTrack>
<Tracks>
{"".join(tracks_xml)}
</Tracks>
<MasterBars>
{"".join(master_bars_xml)}
</MasterBars>
<Bars>
{"".join(bars_xml)}
</Bars>
<Voices>
{"".join(voices_xml)}
</Voices>
<Beats>
{"".join(beats_xml)}
</Beats>
<Notes>
{"".join(notes_xml)}
</Notes>
<Rhythms>
{"".join(rhythm_xmls)}
</Rhythms>
<Assets />
<ScoreViews />
</GPIF>
"""

    # Validate well-formed XML before zipping
    ET.fromstring(gpif_xml.encode("utf-8"))

    meta = json.dumps({"hasAudio": False, "version": "1.0.0"}, indent=4) + "\n"
    with zipfile.ZipFile(out_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("VERSION", "7.0")
        zf.writestr("meta.json", meta)
        zf.writestr("Content/score.gpif", gpif_xml.encode("utf-8"))

    return out_file
