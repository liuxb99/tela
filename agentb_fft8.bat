@echo off
ffmpeg -v error -nostdin -i D:/AI-Work/h3-speed-o87/agent-c/keyframes/kf0_0.1s.png -f rawvideo -pix_fmt rgb24 - > D:/AI-Work/tela-wt-b/agentb_fft8.raw 2> D:/AI-Work/tela-wt-b/agentb_fft8.err
echo RC=%ERRORLEVEL% > D:/AI-Work/tela-wt-b/agentb_fft8.rc
