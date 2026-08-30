import os
import subprocess
import tempfile
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

app = FastAPI(title="Twi Whisper API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "https://medicaltranslate-production-bddf.up.railway.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "/app/models/ggml-twi-small-q8_0.bin"
WHISPER_PATH = "/app/whisper.cpp/build/bin/whisper-cli"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "Twi Whisper API"
    }


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):

    if not audio.filename:
        raise HTTPException(
            status_code=400,
            detail="No audio file provided"
        )

    # Supported input formats
    allowed_extensions = {
        ".mp3",
        ".m4a",
        ".wav",
        ".webm",
        ".ogg",
        ".oga",
        ".flac",
        ".aac",
        ".mp4",
        ".mpeg",
        ".mpga",
        ".wma"
    }

    extension = os.path.splitext(audio.filename)[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported audio format: {extension}. "
                f"Supported formats: {', '.join(sorted(allowed_extensions))}"
            )
        )

    # Create temporary files
    input_path = os.path.join(
        tempfile.gettempdir(),
        f"{uuid.uuid4()}{extension}"
    )

    wav_path = os.path.join(
        tempfile.gettempdir(),
        f"{uuid.uuid4()}.wav"
    )

    output_prefix = os.path.join(
        tempfile.gettempdir(),
        str(uuid.uuid4())
    )

    try:
        # ---------------------------------------------------------
        # 1. Save uploaded audio
        # ---------------------------------------------------------

        print(f"\n========== TRANSCRIPTION START ==========")
        print(f"Original filename: {audio.filename}")
        print(f"File extension: {extension}")
        print(f"Input path: {input_path}")

        audio_data = await audio.read()

        print(f"Uploaded file size: {len(audio_data)} bytes")

        with open(input_path, "wb") as f:
            f.write(audio_data)

        print("Audio file saved successfully.")

        # ---------------------------------------------------------
        # 2. Convert audio to 16 kHz mono WAV using FFmpeg
        # ---------------------------------------------------------

        ffmpeg_command = [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            wav_path
        ]

        print("\n========== FFMPEG ==========")
        print("Running FFmpeg command:")
        print(" ".join(ffmpeg_command))

        ffmpeg_result = subprocess.run(
            ffmpeg_command,
            capture_output=True,
            text=True
        )

        # DEBUG OUTPUT
        print("FFmpeg return code:", ffmpeg_result.returncode)
        print("FFmpeg stdout:")
        print(ffmpeg_result.stdout)

        print("FFmpeg stderr:")
        print(ffmpeg_result.stderr)

        if ffmpeg_result.returncode != 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not process the audio file.\n"
                    f"FFmpeg error: {ffmpeg_result.stderr}"
                )
            )

        print("FFmpeg conversion successful.")
        print(f"Converted WAV: {wav_path}")

        # ---------------------------------------------------------
        # 3. Run Whisper
        # ---------------------------------------------------------

        whisper_command = [
            WHISPER_PATH,
            "-m",
            MODEL_PATH,
            "-f",
            wav_path,
            "-l",
            "sw",
            "-otxt",
            "-of",
            output_prefix,
            "-nt"
        ]

        print("\n========== WHISPER ==========")
        print("Whisper executable:", WHISPER_PATH)
        print("Model path:", MODEL_PATH)
        print("Model exists:", os.path.exists(MODEL_PATH))
        print("WAV exists:", os.path.exists(wav_path))

        print("\nRunning Whisper command:")
        print(" ".join(whisper_command))

        whisper_result = subprocess.run(
            whisper_command,
            capture_output=True,
            text=True
        )

        # DEBUG OUTPUT
        print("\nWhisper return code:", whisper_result.returncode)

        print("\nWhisper stdout:")
        print(whisper_result.stdout)

        print("\nWhisper stderr:")
        print(whisper_result.stderr)

        if whisper_result.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Whisper transcription failed.\n"
                    f"Return code: {whisper_result.returncode}\n"
                    f"Error: {whisper_result.stderr}"
                )
            )

        # ---------------------------------------------------------
        # 4. Read transcription
        # ---------------------------------------------------------

        txt_file = output_prefix + ".txt"

        print("\n========== OUTPUT ==========")
        print("Expected output file:", txt_file)
        print("Output file exists:", os.path.exists(txt_file))

        if not os.path.exists(txt_file):
            raise HTTPException(
                status_code=500,
                detail="Transcription output was not generated."
            )

        with open(txt_file, "r", encoding="utf-8") as f:
            text = f.read().strip()

        print("Transcription:")
        print(text)

        english_text = ""
        if openai_client and text:
            try:
                print("Translating with OpenAI...")
                completion = openai_client.chat.completions.create(
                    model=openai_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a medical translator. Translate Twi patient speech into clear, concise English. "
                                "Focus on the likely twi sound instead of the meaning of the transcripted words because the transcription is noisy ad not so accurate but can detect the twi word sounds. "
                                "Preserve medical information. Do not add or invent information. "
                                "The trascription is already not clear, but in situations where is is too unclear to understand (Use this with caution), return: 'Sound not so clear, please record again'."
                            ),
                        },
                        {"role": "user", "content": text},
                    ],
                )
                english_text = completion.choices[0].message.content or ""
                print("English translation:")
                print(english_text)
            except Exception as e:
                print("OpenAI translation failed:", e)
                english_text = ""

        print("\n========== TRANSCRIPTION COMPLETE ==========\n")

        return {
            "twi_text": text,
            "english_text": english_text,
            "filename": audio.filename,
        }

    except HTTPException:
        raise

    except Exception as e:
        print("\n========== UNEXPECTED ERROR ==========")
        print(type(e).__name__)
        print(str(e))
        print("======================================\n")

        raise HTTPException(
            status_code=500,
            detail=f"Unexpected server error: {str(e)}"
        )

    finally:
        # ---------------------------------------------------------
        # 5. Clean up temporary files
        # ---------------------------------------------------------

        print("Cleaning up temporary files...")

        for path in [
            input_path,
            wav_path,
            output_prefix + ".txt"
        ]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                    print(f"Deleted: {path}")
                except Exception as e:
                    print(f"Could not delete {path}: {e}")
