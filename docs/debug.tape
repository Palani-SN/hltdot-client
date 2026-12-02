# docs/debug.gif: hltdot --replay demo.afraid --debug
# Re-create it from the repo root, with a registry running on 127.0.0.1:8000.
# Needs vhs, ttyd and ffmpeg on PATH, and hltdot installed in the conda env below.
#   1. record (full size, ~10-30 MB, gitignored):
#        vhs docs/debug.tape
#   2. shrink it for the README (900 px, 6 fps, 2x speed):
#        ffmpeg -y -i docs/raw/debug.gif -vf "setpts=0.5*PTS,fps=6,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=32[p];[b][p]paletteuse=dither=none" docs/debug.gif

Output docs/raw/debug.gif

Set Shell "cmd"
Set FontSize 16
Set Width 1200
Set Height 720
Set Padding 20
Set TypingSpeed 40ms
Set Theme "Catppuccin Mocha"

# setup, not recorded: the env, and a short prompt that shows no local path
Hide
Type "call C:\Workspace\Softwares\Miniforge3\Scripts\activate.bat hltdot-client && prompt $$$S && cls"
Enter
Sleep 3s
Show

Type "hltdot --model gemma_3_1b --replay demo.afraid --debug --to 127.0.0.1:8000"
Sleep 500ms
Enter

# the model loading is not recorded: the GIF picks up once the session is open
Hide
Wait+Screen@5m /layers:/
Show

# the replay, until the shell prompt comes back
Wait@10m /^\$\s*$/
Sleep 4s
