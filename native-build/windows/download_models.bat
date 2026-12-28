@echo off
setlocal enabledelayedexpansion
REM Download all AudioMuse-AI ML models from GitHub releases
REM Total: ~2.2 GB compressed, ~4.5 GB extracted

set MODEL_REL=v5.0.0-model
set DCLAP_REL=v1
set SAE_REL=v1
set BASE=https://github.com/NeptuneHub/AudioMuse-AI/releases/download/%MODEL_REL%
set DCLAP=https://github.com/NeptuneHub/AudioMuse-AI-DCLAP/releases/download/%DCLAP_REL%
set SAE=https://github.com/NeptuneHub/AudioMuse-AI-SAE/releases/download/%SAE_REL%

if not exist model mkdir model

echo ============================================================
echo Downloading AudioMuse-AI models (~2.2 GB total)
echo ============================================================

echo.
echo [1/14] musicnn_embedding.onnx (~5 MB)
curl -fsSL -o model\musicnn_embedding.onnx %BASE%/musicnn_embedding.onnx
if errorlevel 1 exit /b 1

echo [2/14] musicnn_prediction.onnx (~19 MB)
curl -fsSL -o model\musicnn_prediction.onnx %BASE%/musicnn_prediction.onnx
if errorlevel 1 exit /b 1

echo [3/14] clap_text_model.onnx (~478 MB)
curl -fsSL -o model\clap_text_model.onnx %BASE%/clap_text_model.onnx
if errorlevel 1 exit /b 1

echo [4/14] model_epoch_36.onnx (~1 MB)
curl -fsSL -o model\model_epoch_36.onnx %DCLAP%/model_epoch_36.onnx
if errorlevel 1 exit /b 1

echo [5/14] model_epoch_36.onnx.data (~20 MB)
curl -fsSL -o model\model_epoch_36.onnx.data %DCLAP%/model_epoch_36.onnx.data
if errorlevel 1 exit /b 1

echo [6/14] dclap_sae_k20_d1024_best_encoder.onnx (~2 MB)
curl -fsSL -o model\dclap_sae_k20_d1024_best_encoder.onnx %SAE%/dclap_sae_k20_d1024_best_encoder.onnx
if errorlevel 1 exit /b 1

echo [7/14] dclap_sae_k20_d1024_best_decoder.onnx (~2 MB)
curl -fsSL -o model\dclap_sae_k20_d1024_best_decoder.onnx %SAE%/dclap_sae_k20_d1024_best_decoder.onnx
if errorlevel 1 exit /b 1

echo [8/14] huggingface_models.tar.gz (~985 MB)
curl -fsSL -o model\huggingface_models.tar.gz %BASE%/huggingface_models.tar.gz
if errorlevel 1 exit /b 1

echo [9/14] lyrics_model_student_v2.tar.gz (~330 MB)
curl -fsSL -o model\lyrics_model_student_v2.tar.gz %BASE%/lyrics_model_student_v2.tar.gz
if errorlevel 1 exit /b 1

echo [10/14] lyrics_model_silero_vad.tar.gz (~2 MB)
curl -fsSL -o model\lyrics_model_silero_vad.tar.gz %BASE%/lyrics_model_silero_vad.tar.gz
if errorlevel 1 exit /b 1

echo [11/14] lyrics_model_gte_vnni.tar.gz (~325 MB)
curl -fsSL -o model\lyrics_model_gte_vnni.tar.gz %BASE%/lyrics_model_gte_vnni.tar.gz
if errorlevel 1 exit /b 1

echo [12/14] neural_fingerprint.onnx (~71 MB)
curl -fsSL -o model\neural_fingerprint.onnx %BASE%/neural_fingerprint.onnx
if errorlevel 1 exit /b 1

echo [13/14] neural_fingerprint_pq.npz (~130 KB)
curl -fsSL -o model\neural_fingerprint_pq.npz %BASE%/neural_fingerprint_pq.npz
if errorlevel 1 exit /b 1

echo [14/14] beat_this_small.onnx (~10 MB)
curl -fsSL -o model\beat_this_small.onnx %BASE%/beat_this_small.onnx
if errorlevel 1 exit /b 1

echo.
echo ============================================================
echo All downloads complete. Now extracting tarballs...
echo ============================================================

echo Extracting huggingface models...
mkdir model\huggingface 2>nul
tar -xzf model\huggingface_models.tar.gz -C model\huggingface
if errorlevel 1 exit /b 1
del model\huggingface_models.tar.gz

echo Trimming HF cache to roberta-base tokenizer only...
if exist "model\huggingface\hub\models--bert-base-uncased" rmdir /s /q "model\huggingface\hub\models--bert-base-uncased"
if exist "model\huggingface\hub\models--facebook--bart-base" rmdir /s /q "model\huggingface\hub\models--facebook--bart-base"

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
