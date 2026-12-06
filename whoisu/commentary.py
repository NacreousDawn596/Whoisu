"""Small, deliberately playful observer notes for the scene HUD.

These are deterministic text templates, not generated claims about model intent.
They turn detected labels and simple box geometry into short visual observations.
"""
from __future__ import annotations

from .detection import Detection


THOUGHTS: dict[str, tuple[str, ...]] = {
    "PERSON": (
        "someone's weaving through the crowd.",
        "people everywhere down there, huh.",
        "a little human traffic jam.",
        "someone's just passing through.",
    ),
    "CAMERA": (
        "what's this camera watching?",
        "tiny eye on the whole street.",
        "wonder who's watching the watcher.",
    ),
    "POLE": (
        "pole. long hehe.",
        "that's a tall one.",
        "holding up more than it looks.",
    ),
    "BILLBOARD": (
        "another ad fighting for attention.",
        "the skyline has a lot to say.",
        "that's one expensive rectangle.",
    ),
    "DISPLAY": (
        "bright screen. hard to ignore.",
        "another little window to the internet.",
        "this one's definitely trying to get noticed.",
    ),
    "DISPLAY BOARD": (
        "someone's got a lot to announce.",
        "public information, dramatically presented.",
    ),
    "SIGN": (
        "somebody really wants us to read that.",
        "a little street-level instruction.",
        "pointing people somewhere, probably.",
    ),
    "POSTER": (
        "paper advertisement, still holding on.",
        "a tiny story pasted onto the city.",
    ),
    "WINDOW": (
        "window after window, huh.",
        "wonder what's happening behind that glass.",
        "the building's keeping its eyes open.",
    ),
    "DOOR": (
        "wonder where this entrance leads.",
        "a way in, or a way out.",
    ),
    "AIR CONDITIONER": (
        "that unit's having a day outside.",
        "keeping the building cool, hopefully.",
    ),
    "PANEL": (
        "what's behind this little control panel?",
        "a lot of buttons hiding somewhere.",
    ),
    "UTILITY BOX": (
        "some wiring business going on here.",
        "city infrastructure doing its thing.",
    ),
    "UTILITY CABINET": (
        "something important is humming in there.",
        "not glamorous, probably very necessary.",
    ),
    "SPEAKER": (
        "wonder what's coming out of that speaker.",
        "the street might have a soundtrack.",
    ),
    "ORNAMENT": (
        "little decorative detail. nice.",
        "someone cared about this tiny detail.",
    ),
    "SCULPTURE": (
        "someone put a statue right there.",
        "a little art break in the concrete.",
    ),
    "MANHOLE COVER": (
        "city's little metal lid.",
        "there's a whole other world underneath.",
    ),
    "DRAIN COVER": (
        "water goes somewhere, I guess.",
        "quietly doing the unglamorous work.",
    ),
    "VENDING MACHINE": (
        "snack machine spotted. priorities.",
        "a little convenience in the concrete.",
    ),
    "KIOSK": (
        "small booth, lots of possibilities.",
        "someone's tiny corner of the city.",
    ),
    "BUS STOP SHELTER": (
        "somewhere to wait out the traffic.",
        "the next ride can't be too far.",
    ),
    "VEHICLE": (
        "just another machine in the flow.",
        "traffic has its own little rhythm.",
    ),
    "CAR": (
        "another car in the city shuffle.",
        "trying to find its way through.",
    ),
    "BUS": (
        "big ride, lots of tiny destinations.",
        "carrying half a little neighbourhood.",
    ),
    "BICYCLE": (
        "squeezing through the city on two wheels.",
        "a quieter way to get around.",
    ),
    "MOTORCYCLE": (
        "small footprint, loud entrance.",
        "slipping through the traffic.",
    ),
}


def make_observation(
    detection: Detection,
    occurrence_count: int = 1,
    frame_shape: tuple[int, ...] | None = None,
) -> str:
    """Create a concise, natural-language note for one detection."""
    family = detection.family.upper()
    object_id = detection.object_id or 1
    options = THOUGHTS.get(
        family,
        (
            "huh. haven't seen one of these in a while.",
            "not sure what that is, but it caught my eye.",
            "one odd little detail in a busy scene.",
            "keeping this one on the list.",
        ),
    )
    note = options[(object_id - 1) % len(options)]

    if occurrence_count > 1 and family not in {"PERSON", "CAR", "BUS"}:
        if object_id % 2 == 0:
            note = f"there are {occurrence_count} of these around."
        elif frame_shape is not None:
            note = f"another one. that's {occurrence_count} now."

    _, _, box_width, box_height = detection.bbox
    if box_height > box_width * 2.4 and family not in {"PERSON", "POLE"}:
        note = note.rstrip(".") + ". rather tall, too."
    elif box_width > box_height * 2.6 and family not in {"BILLBOARD", "DISPLAY"}:
        note = note.rstrip(".") + ". quite a long one."

    if frame_shape is not None:
        frame_area = max(1, frame_shape[0] * frame_shape[1])
        if detection.area < frame_area * 0.0008 and object_id % 3 == 0:
            note = note.rstrip(".") + ". tiny from here."

    return note
