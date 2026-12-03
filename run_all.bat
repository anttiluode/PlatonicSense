@echo off
REM PlatonicSense - run from this folder, with PlatonicDreamProjector cloned next to it
REM (..\PlatonicDreamProjector\runs\qwen17 must hold jspace.npz with Qwen's J).
python3.13 extract.py
python3.13 analyze.py
python3.13 steer.py
python3.13 perceive.py --word dog --dream
python3.13 perceive.py --word bell --path LAL --dream
python3.13 listen.py --gen
python3.13 tci.py
python3.13 stream.py --esc church_bells
python3.13 audit.py
python3.13 layers.py
python3.13 workspace.py
python3.13 quietshort.py
python3.13 sequence.py
python3.13 slotclock.py
python3.13 gaptime.py
python3.13 doors.py
python3.13 ablate.py
