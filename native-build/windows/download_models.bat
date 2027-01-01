@echo off
setlocal enabledelayedexpansion
REM Download all AudioMuse-AI ML models from GitHub releases
REM Total: ~1 GB compressed, ~1.2 GB extracted

set MODEL_REL=v5.0.0-model
set DCLAP_REL=v2
set SAE_REL=v1
set BASE=https://github.com/NeptuneHub/AudioMuse-AI/releases/download/%MODEL_REL%
set DCLAP=https://github.com/NeptuneHub/AudioMuse-AI-DCLAP/releases/download/%DCLAP_REL%
set SAE=https://github.com/NeptuneHub/AudioMuse-AI-SAE/releases/download/%SAE_REL%

if not exist model mkdir model

echo ============================================================
echo Downloading AudioMuse-AI models (~1 GB total)
echo ============================================================

echo.
echo [1/12] musicnn_embedding.onnx (~5 MB)
curl -fsSL -o model\musicnn_embedding.onnx %BASE%/musicnn_embedding.onnx
if errorlevel 1 exit /b 1

echo [2/12] musicnn_prediction.onnx (~19 MB)
curl -fsSL -o model\musicnn_prediction.onnx %BASE%/musicnn_prediction.onnx
if errorlevel 1 exit /b 1

echo [3/12] dclap2_audio_best.onnx (~21 MB)
curl -fsSL -o model\dclap2_audio_best.onnx %DCLAP%/dclap2_audio_best.onnx
if errorlevel 1 exit /b 1

echo [4/12] dclap2_text_best.onnx (~249 MB)
curl -fsSL -o model\dclap2_text_best.onnx %DCLAP%/dclap2_text_best.onnx
if errorlevel 1 exit /b 1

echo [5/12] dclap_sae_k20_d1024_best_encoder.onnx (~2 MB)
curl -fsSL -o model\dclap_sae_k20_d1024_best_encoder.onnx %SAE%/dclap_sae_k20_d1024_best_encoder.onnx
if errorlevel 1 exit /b 1

echo [6/12] dclap_sae_k20_d1024_best_decoder.onnx (~2 MB)
curl -fsSL -o model\dclap_sae_k20_d1024_best_decoder.onnx %SAE%/dclap_sae_k20_d1024_best_decoder.onnx
if errorlevel 1 exit /b 1

echo [7/12] lyrics_model_student_v2.tar.gz (~330 MB)
curl -fsSL -o model\lyrics_model_student_v2.tar.gz %BASE%/lyrics_model_student_v2.tar.gz
if errorlevel 1 exit /b 1

echo [8/12] lyrics_model_silero_vad.tar.gz (~2 MB)
curl -fsSL -o model\lyrics_model_silero_vad.tar.gz %BASE%/lyrics_model_silero_vad.tar.gz
if errorlevel 1 exit /b 1

echo [9/12] lyrics_model_gte_vnni.tar.gz (~325 MB)
curl -fsSL -o model\lyrics_model_gte_vnni.tar.gz %BASE%/lyrics_model_gte_vnni.tar.gz
if errorlevel 1 exit /b 1

echo [10/12] neural_fingerprint.onnx (~71 MB)
curl -fsSL -o model\neural_fingerprint.onnx %BASE%/neural_fingerprint.onnx
if errorlevel 1 exit /b 1

echo [11/12] neural_fingerprint_pq.npz (~130 KB)
curl -fsSL -o model\neural_fingerprint_pq.npz %BASE%/neural_fingerprint_pq.npz
if errorlevel 1 exit /b 1

echo [12/12] beat_this_small.onnx (~10 MB)
curl -fsSL -o model\beat_this_small.onnx %BASE%/beat_this_small.onnx
if errorlevel 1 exit /b 1

echo.
echo ============================================================
echo All downloads complete. Now extracting tarballs...
echo ============================================================

echo Extracting lyrics student...
tar -xzf model\lyrics_model_student_v2.tar.gz -C model
if errorlevel 1 exit /b 1
del model\lyrics_model_student_v2.tar.gz

echo Extracting silero VAD model...
tar -xzf model\lyrics_model_silero_vad.tar.gz -C model
if errorlevel 1 exit /b 1
del model\lyrics_model_silero_vad.tar.gz

echo Extracting GTE model...
tar -xzf model\lyrics_model_gte_vnni.tar.gz -C model
if errorlevel 1 exit /b 1
del model\lyrics_model_gte_vnni.tar.gz

echo.
echo ============================================================
echo ALL DONE - Models are ready in .\model\
echo ============================================================
dir /s model\*.onnx 2>nul
