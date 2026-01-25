"""Advanced Audio Semantic Extractor with Multi-Engine Transcription.

Extracts events, entities, and semantic content from audio files.

Supported Engines (in priority order):
1. OpenAI Whisper (local) - Best accuracy, works offline, GPU accelerated
2. SpeechRecognition (Google API) - Fallback, requires internet
3. Mock mode - For testing cross-modal scenarios

Supported Formats: WAV, MP3, FLAC, M4A, OGG, WEBM, AAC, WMA

Requirements:
- For Whisper: pip install openai-whisper (requires ffmpeg)
- For SpeechRecognition: pip install SpeechRecognition pydub
- ffmpeg: winget install Gyan.FFmpeg (Windows) or apt install ffmpeg (Linux)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import tempfile
import os
import time

import structlog

from src.core.schema import Entity, Relation
from src.extractors.base import BaseExtractor

logger = structlog.get_logger(__name__)

# ============================================================================
# Check for available transcription engines
# ============================================================================

# Check for Whisper availability (preferred - local, accurate)
try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    whisper = None

# Check for SpeechRecognition availability (fallback - needs internet)
try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False
    sr = None

# Check for pydub availability (for audio conversion)
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    AudioSegment = None

# Supported audio formats
SUPPORTED_FORMATS = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.webm', '.aac', '.wma'}


@dataclass
class TranscriptionResult:
    """Result from audio transcription.
    
    Attributes:
        text: Transcribed text
        language: Detected language code (e.g., 'en', 'es')
        confidence: Overall transcription confidence (0-1)
        segments: List of time-aligned segments (if available)
        engine: Which engine was used ('whisper', 'google', 'mock')
        duration_seconds: Audio duration in seconds
        processing_time_ms: Time taken to transcribe in milliseconds
    """
    text: str
    language: str = "en"
    confidence: float = 0.9
    segments: list[dict] = field(default_factory=list)
    engine: str = "unknown"
    duration_seconds: float = 0.0
    processing_time_ms: float = 0.0


@dataclass
class AudioEvent:
    """Detected audio event (speech, music, sound effect).
    
    Attributes:
        event_type: Type of audio event
        start_time: Start time in seconds
        end_time: End time in seconds
        confidence: Detection confidence
        label: Human-readable label
    """
    event_type: Literal["speech", "music", "sound_effect", "silence"]
    start_time: float
    end_time: float
    confidence: float
    label: str = ""


@dataclass
class MockAudioScenario:
    """A mock audio scenario for testing cross-modal interactions.
    
    Attributes:
        name: Scenario name for logging.
        entities: Mock entities to return.
        relations: Mock relations to return.
        description: Human-readable description of what the audio "contains".
    """
    name: str
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    description: str = ""


# Pre-defined mock scenarios for testing
MOCK_SCENARIOS: dict[str, MockAudioScenario] = {
    "sunny_weather": MockAudioScenario(
        name="sunny_weather",
        description="Audio indicates sunny weather (birds chirping, no rain)",
        entities=[
            Entity(
                id="audio_e0",
                label="sunny",
                type="WEATHER",
                source_modality="audio",
                confidence=0.85,
                attributes={"audio_cue": "birds_chirping", "mock": True},
            ),
        ],
    ),
    "rainy_weather": MockAudioScenario(
        name="rainy_weather", 
        description="Audio indicates rainy weather (rain sounds)",
        entities=[
            Entity(
                id="audio_e0",
                label="raining",
                type="WEATHER",
                source_modality="audio",
                confidence=0.90,
                attributes={"audio_cue": "rain_sounds", "mock": True},
            ),
        ],
    ),
    "dog_barking": MockAudioScenario(
        name="dog_barking",
        description="Audio of a dog barking",
        entities=[
            Entity(
                id="audio_e0",
                label="dog",
                type="ANIMAL",
                source_modality="audio",
                confidence=0.88,
                attributes={"audio_cue": "barking", "mock": True},
            ),
        ],
    ),
    "cat_meowing": MockAudioScenario(
        name="cat_meowing",
        description="Audio of a cat meowing (contradicts 'dog' in text)",
        entities=[
            Entity(
                id="audio_e0",
                label="cat",
                type="ANIMAL",
                source_modality="audio",
                confidence=0.87,
                attributes={"audio_cue": "meowing", "mock": True},
            ),
        ],
    ),
    "office_sounds": MockAudioScenario(
        name="office_sounds",
        description="Office environment sounds (keyboards, chatter)",
        entities=[
            Entity(
                id="audio_e0",
                label="office",
                type="LOCATION",
                source_modality="audio",
                confidence=0.75,
                attributes={"audio_cue": "keyboard_typing", "mock": True},
            ),
        ],
    ),
}


class AudioExtractor(BaseExtractor):
    """Advanced audio semantic extractor with multi-engine support.

    Supports multiple transcription engines with automatic fallback:
    1. Whisper (local, GPU accelerated, best accuracy)
    2. SpeechRecognition/Google (cloud, requires internet)
    3. Mock mode (for testing cross-modal logic)

    Features:
    - Multi-format support (WAV, MP3, FLAC, M4A, OGG, WEBM, AAC, WMA)
    - Automatic format conversion via ffmpeg
    - Time-aligned transcription segments (Whisper)
    - Language detection (Whisper)
    - Entity extraction from transcripts via spaCy
    - Mock mode for testing contradictions

    Example:
        >>> # Automatic engine selection (prefers Whisper)
        >>> extractor = AudioExtractor()
        >>> entities, relations = extractor.extract("interview.mp3")
        
        >>> # Force specific engine
        >>> extractor = AudioExtractor(engine="whisper", whisper_model="medium")
        >>> result = extractor.transcribe_advanced("lecture.wav")
        
        >>> # Mock mode for testing
        >>> extractor = AudioExtractor(mock_scenario="rainy_weather")
        >>> entities, relations = extractor.extract(None)
    """

    # Whisper model sizes: tiny, base, small, medium, large
    # Trade-off: tiny=fast/less accurate, large=slow/most accurate
    WHISPER_MODELS = ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]

    def __init__(
        self, 
        model_name: str = "auto",
        mock_scenario: str | None = None,
        engine: Literal["auto", "whisper", "google", "mock"] = "auto",
        whisper_model: str = "base",
        language: str | None = None,
    ) -> None:
        """Initialize the audio extractor.

        Args:
            model_name: Model identifier (default: "auto" for automatic selection)
            mock_scenario: Name of mock scenario to use for testing.
                Available: sunny_weather, rainy_weather, dog_barking, cat_meowing, office_sounds
            engine: Transcription engine to use:
                - "auto": Use best available (Whisper > Google > Mock)
                - "whisper": Force OpenAI Whisper (local, offline)
                - "google": Force Google Speech API (online)
                - "mock": Force mock mode
            whisper_model: Whisper model size (tiny/base/small/medium/large)
                - tiny: ~1GB VRAM, fastest, least accurate
                - base: ~1GB VRAM, good balance (default)
                - small: ~2GB VRAM, better accuracy
                - medium: ~5GB VRAM, high accuracy
                - large: ~10GB VRAM, best accuracy
            language: Force specific language code (e.g., 'en', 'es'). 
                None = auto-detect (Whisper only)
        """
        # Determine actual engine
        if engine == "auto":
            if mock_scenario:
                actual_engine = "mock"
            elif WHISPER_AVAILABLE:
                actual_engine = "whisper"
            elif SPEECH_RECOGNITION_AVAILABLE:
                actual_engine = "google"
            else:
                actual_engine = "mock"
        else:
            actual_engine = engine
        
        super().__init__(modality="audio", model_name=f"{actual_engine}:{whisper_model}")
        
        self.engine = actual_engine
        self.whisper_model_name = whisper_model
        self.language = language
        self.mock_scenario = mock_scenario
        
        # Internal state
        self._whisper_model = None
        self._recognizer = None
        self._text_extractor = None
        self._scenario: MockAudioScenario | None = None
        
        # Setup mock scenario if specified
        if mock_scenario:
            if mock_scenario in MOCK_SCENARIOS:
                self._scenario = MOCK_SCENARIOS[mock_scenario]
                logger.info(
                    "audio_extractor_mock_mode",
                    scenario=mock_scenario,
                    description=self._scenario.description,
                )
            else:
                logger.warning(
                    "unknown_mock_scenario",
                    scenario=mock_scenario,
                    available=list(MOCK_SCENARIOS.keys()),
                )
        
        # Log engine selection
        logger.info(
            "audio_extractor_initialized",
            engine=self.engine,
            whisper_model=whisper_model if actual_engine == "whisper" else None,
            whisper_available=WHISPER_AVAILABLE,
            google_available=SPEECH_RECOGNITION_AVAILABLE,
            pydub_available=PYDUB_AVAILABLE,
        )
    
    # ========================================================================
    # Lazy Initialization
    # ========================================================================
    
    def _init_whisper(self):
        """Lazy-initialize Whisper model."""
        if self._whisper_model is None and WHISPER_AVAILABLE:
            logger.info("loading_whisper_model", model=self.whisper_model_name)
            start = time.perf_counter()
            self._whisper_model = whisper.load_model(self.whisper_model_name)
            elapsed = (time.perf_counter() - start) * 1000
            logger.info("whisper_model_loaded", model=self.whisper_model_name, time_ms=elapsed)
        return self._whisper_model
    
    def _init_recognizer(self):
        """Lazy-initialize the speech recognizer (Google)."""
        if self._recognizer is None and SPEECH_RECOGNITION_AVAILABLE:
            self._recognizer = sr.Recognizer()
            logger.debug("speech_recognizer_initialized")
        return self._recognizer
    
    def _init_text_extractor(self):
        """Lazy-initialize the text extractor for entity extraction."""
        if self._text_extractor is None:
            from src.extractors.text_extractor import TextExtractor
            self._text_extractor = TextExtractor(model_name="en_core_web_sm")
            logger.debug("text_extractor_initialized_for_audio")
        return self._text_extractor
    
    # ========================================================================
    # Audio Conversion
    # ========================================================================
    
    def _convert_to_wav(self, audio_path: Path) -> Path | None:
        """Convert audio file to WAV format for processing.
        
        Args:
            audio_path: Path to audio file (mp3, m4a, ogg, etc.)
            
        Returns:
            Path to temporary WAV file or None if conversion failed.
        """
        if not PYDUB_AVAILABLE:
            logger.warning("pydub_not_available", message="Install pydub and ffmpeg for format conversion")
            return None
        
        try:
            # Load audio file (pydub auto-detects format)
            audio = AudioSegment.from_file(str(audio_path))
            
            # Export to temporary WAV file
            temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            audio.export(temp_wav.name, format='wav')
            logger.debug("audio_converted_to_wav", source=audio_path.name, temp=temp_wav.name)
            return Path(temp_wav.name)
            
        except Exception as e:
            logger.warning("audio_conversion_failed", error=str(e), path=audio_path.name)
            return None
    
    def _get_audio_duration(self, audio_path: Path) -> float:
        """Get audio duration in seconds."""
        if not PYDUB_AVAILABLE:
            return 0.0
        try:
            audio = AudioSegment.from_file(str(audio_path))
            return len(audio) / 1000.0  # pydub returns milliseconds
        except:
            return 0.0
    
    # ========================================================================
    # Transcription Engines
    # ========================================================================
    
    def _transcribe_whisper(self, audio_path: Path) -> TranscriptionResult | None:
        """Transcribe using OpenAI Whisper (local, offline).
        
        Features:
        - Works offline (no internet required)
        - GPU accelerated (if available)
        - Language detection
        - Time-aligned segments
        - Best accuracy
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            TranscriptionResult or None if failed
        """
        if not WHISPER_AVAILABLE:
            return None
        
        model = self._init_whisper()
        if model is None:
            return None
        
        try:
            start = time.perf_counter()
            
            # Transcribe with Whisper
            options = {}
            if self.language:
                options["language"] = self.language
            
            result = model.transcribe(str(audio_path), **options)
            
            elapsed = (time.perf_counter() - start) * 1000
            
            # Extract segments with timing
            segments = []
            for seg in result.get("segments", []):
                segments.append({
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                    "text": seg.get("text", "").strip(),
                    "confidence": seg.get("no_speech_prob", 0),
                })
            
            transcription = TranscriptionResult(
                text=result.get("text", "").strip(),
                language=result.get("language", "en"),
                confidence=0.95,  # Whisper is generally very accurate
                segments=segments,
                engine="whisper",
                duration_seconds=self._get_audio_duration(audio_path),
                processing_time_ms=elapsed,
            )
            
            logger.info(
                "whisper_transcription_complete",
                path=audio_path.name,
                language=transcription.language,
                length=len(transcription.text),
                segments=len(segments),
                time_ms=elapsed,
            )
            
            return transcription
            
        except Exception as e:
            logger.error("whisper_transcription_failed", error=str(e), path=audio_path.name)
            return None
    
    def _transcribe_google(self, audio_path: Path) -> TranscriptionResult | None:
        """Transcribe using Google Speech API (online).
        
        Features:
        - Works without GPU
        - Reasonable accuracy
        - Requires internet connection
        
        Args:
            audio_path: Path to audio file (must be WAV/FLAC)
            
        Returns:
            TranscriptionResult or None if failed
        """
        if not SPEECH_RECOGNITION_AVAILABLE:
            return None
        
        recognizer = self._init_recognizer()
        if recognizer is None:
            return None
        
        temp_wav = None
        original_path = audio_path
        
        try:
            start = time.perf_counter()
            
            # Convert if not WAV/FLAC
            if audio_path.suffix.lower() not in ['.wav', '.flac', '.aiff']:
                temp_wav = self._convert_to_wav(audio_path)
                if temp_wav:
                    audio_path = temp_wav
                else:
                    return None
            
            # Record audio
            with sr.AudioFile(str(audio_path)) as source:
                audio = recognizer.record(source)
            
            # Transcribe
            language = self.language or "en-US"
            text = recognizer.recognize_google(audio, language=language)
            
            elapsed = (time.perf_counter() - start) * 1000
            
            transcription = TranscriptionResult(
                text=text,
                language=language.split("-")[0],  # Extract language code
                confidence=0.85,  # Google is reasonably accurate
                segments=[],  # Google doesn't provide timing
                engine="google",
                duration_seconds=self._get_audio_duration(original_path),
                processing_time_ms=elapsed,
            )
            
            logger.info(
                "google_transcription_complete",
                path=original_path.name,
                length=len(text),
                time_ms=elapsed,
            )
            
            return transcription
            
        except sr.UnknownValueError:
            logger.warning("google_speech_not_understood", path=original_path.name)
            return TranscriptionResult(
                text="",
                engine="google",
                confidence=0.0,
                duration_seconds=self._get_audio_duration(original_path),
            )
        except sr.RequestError as e:
            logger.error("google_api_error", error=str(e))
            return None
        except Exception as e:
            logger.error("google_transcription_failed", error=str(e))
            return None
        finally:
            # Clean up temp file
            if temp_wav and temp_wav.exists():
                try:
                    os.unlink(temp_wav)
                except:
                    pass
    
    # ========================================================================
    # Public Transcription API
    # ========================================================================
    
    def transcribe(self, audio_path: str | Path) -> str | None:
        """Transcribe an audio file to text (simple API).
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Transcribed text or None if failed
        """
        result = self.transcribe_advanced(audio_path)
        return result.text if result and result.text else None
    
    def transcribe_advanced(self, audio_path: str | Path) -> TranscriptionResult | None:
        """Transcribe with full metadata (advanced API).
        
        Returns detailed transcription including:
        - Time-aligned segments (Whisper only)
        - Language detection
        - Confidence scores
        - Processing metrics
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            TranscriptionResult with full metadata, or None if failed
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            logger.error("audio_file_not_found", path=str(audio_path))
            return None
        
        if audio_path.suffix.lower() not in SUPPORTED_FORMATS:
            logger.warning(
                "unsupported_audio_format",
                format=audio_path.suffix,
                supported=list(SUPPORTED_FORMATS),
            )
            return None
        
        # Try engines in order of preference
        if self.engine == "whisper":
            result = self._transcribe_whisper(audio_path)
            if result is None:
                logger.warning("whisper_fallback_to_google")
                result = self._transcribe_google(audio_path)
        elif self.engine == "google":
            result = self._transcribe_google(audio_path)
        elif self.engine == "mock":
            result = TranscriptionResult(
                text="Mock transcription for testing",
                engine="mock",
                confidence=1.0,
            )
        else:
            # Auto mode - try Whisper first, then Google
            result = self._transcribe_whisper(audio_path)
            if result is None:
                result = self._transcribe_google(audio_path)
        
        return result
    
    # ========================================================================
    # Entity Extraction
    # ========================================================================

    def extract_entities(self, data: Any) -> list[Entity]:
        """Extract entities from audio.

        Modes:
        - If data is a file path: Transcribes and extracts entities
        - If mock scenario is set: Returns predefined mock entities
        - If data is a string: Treats as transcript text

        Args:
            data: Audio file path (str/Path), transcript text (str), or None for mock mode.

        Returns:
            List of entities extracted from audio.
        """
        # Mock mode - return predefined entities
        if self._scenario:
            logger.debug(
                "mock_audio_entities",
                scenario=self.mock_scenario,
                count=len(self._scenario.entities),
            )
            return [
                Entity(
                    id=e.id,
                    label=e.label,
                    type=e.type,
                    source_modality=e.source_modality,
                    confidence=e.confidence,
                    attributes=e.attributes.copy() if e.attributes else None,
                )
                for e in self._scenario.entities
            ]
        
        # Determine if data is a path or transcript text
        transcript = None
        audio_file = "unknown"
        transcription_result = None
        
        if data is not None:
            if isinstance(data, (str, Path)):
                path = Path(data) if isinstance(data, str) else data
                if path.exists() and path.suffix.lower() in SUPPORTED_FORMATS:
                    # It's an audio file - transcribe it
                    transcription_result = self.transcribe_advanced(path)
                    if transcription_result and transcription_result.text:
                        transcript = transcription_result.text
                        audio_file = path.name
                elif isinstance(data, str):
                    # Treat as transcript text
                    transcript = data
                    audio_file = "direct_text"
        
        if not transcript:
            logger.debug("audio_entity_extraction_skipped", reason="no_transcript")
            return []
        
        # Use text extractor to get entities from transcript
        text_extractor = self._init_text_extractor()
        text_entities, _ = text_extractor.extract(transcript)
        
        # Convert to audio entities
        entities = []
        for i, e in enumerate(text_entities):
            audio_entity = Entity(
                id=f"audio_e{i}",
                label=e.label,
                type=e.type,
                source_modality="audio",
                confidence=e.confidence * 0.9,  # Slightly lower for transcribed audio
                attributes={
                    **(e.attributes or {}),
                    "from_transcript": True,
                    "audio_file": audio_file,
                    "engine": transcription_result.engine if transcription_result else "direct",
                    "language": transcription_result.language if transcription_result else "unknown",
                },
            )
            entities.append(audio_entity)
        
        logger.debug(
            "audio_entities_extracted",
            count=len(entities),
            audio_file=audio_file,
            engine=transcription_result.engine if transcription_result else "direct",
        )
        return entities

    def extract_relations(
        self, data: Any, entities: list[Entity]
    ) -> list[Relation]:
        """Extract relations from audio.

        In mock mode, returns predefined relations for testing.
        Otherwise, returns empty list (relation extraction from audio TBD).

        Args:
            data: Audio data (ignored in most modes).
            entities: Previously extracted entities.

        Returns:
            List of relations (mock or empty).
        """
        if self._scenario:
            logger.debug(
                "mock_audio_relations",
                scenario=self.mock_scenario,
                count=len(self._scenario.relations),
            )
            return list(self._scenario.relations)
        
        logger.debug("audio_relation_extraction_skipped", reason="not_implemented")
        return []
    
    # ========================================================================
    # Utility Methods
    # ========================================================================
    
    def get_audio_info(self, audio_path: str | Path) -> dict:
        """Get audio file information.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with audio info (duration, format, etc.)
        """
        audio_path = Path(audio_path)
        
        info = {
            "path": str(audio_path),
            "name": audio_path.name,
            "format": audio_path.suffix.lower(),
            "exists": audio_path.exists(),
            "size_bytes": audio_path.stat().st_size if audio_path.exists() else 0,
        }
        
        if audio_path.exists() and PYDUB_AVAILABLE:
            try:
                audio = AudioSegment.from_file(str(audio_path))
                info.update({
                    "duration_seconds": len(audio) / 1000.0,
                    "channels": audio.channels,
                    "sample_rate": audio.frame_rate,
                    "sample_width": audio.sample_width,
                })
            except Exception as e:
                info["error"] = str(e)
        
        return info
    
    @classmethod
    def list_mock_scenarios(cls) -> list[str]:
        """List available mock scenarios.
        
        Returns:
            List of scenario names.
        """
        return list(MOCK_SCENARIOS.keys())
    
    @classmethod
    def get_available_engines(cls) -> dict[str, bool]:
        """Get availability of transcription engines.
        
        Returns:
            Dictionary mapping engine name to availability.
        """
        return {
            "whisper": WHISPER_AVAILABLE,
            "google": SPEECH_RECOGNITION_AVAILABLE,
            "pydub": PYDUB_AVAILABLE,
        }
    
    @classmethod
    def create_custom_mock(
        cls,
        entities: list[Entity],
        relations: list[Relation] | None = None,
    ) -> "AudioExtractor":
        """Create an AudioExtractor with custom mock entities.
        
        Useful for testing specific contradiction scenarios.
        
        Args:
            entities: Custom entities to return.
            relations: Custom relations to return.
            
        Returns:
            AudioExtractor configured with custom mock data.
        """
        extractor = cls(mock_scenario=None, engine="mock")
        extractor._scenario = MockAudioScenario(
            name="custom",
            entities=entities,
            relations=relations or [],
            description="Custom mock scenario",
        )
        logger.info("audio_extractor_custom_mock", entity_count=len(entities))
        return extractor
