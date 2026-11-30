"""Sound for the simulations: events detected in the exported frames, synthesised or recorded sounds
for them, mixed in sync with the edited clip.

    audio/events.py   what happens and where: water impacts, bubbles and drops, bodies hitting
                      things, tearing, snapping and slipping cloth, the pour (<sim>/audio/events.json)
    audio/synth.py    sound generators (bubbles after Minnaert and van den Doel, splashes, modal knocks,
                      whooshes, the garden), rendered in physical time at any rate (slow motion)
    audio/library.py  the CC0 recordings that may replace generators (assets/audio, from Freesound)
    audio/mix.py      the soundtrack of a clip: events placed on the edit's time line, slowed down with
                      the picture, panned by the camera, ambience, loudness -16 LUFS, muxed into the MP4
"""
