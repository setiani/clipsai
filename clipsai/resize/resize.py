"""
Resize an asset's media to a 9:16 aspect ratio.
"""
# standard library imports
import logging

# current package imports
from .crops import Crops
from .resizer import Resizer
from .vid_proc import detect_scenes

# local package imports
from clipsai.media.audiovideo_file import AudioVideoFile

ROI_STRATEGIES = ("face", "motion")


def _motion_segments(
    scene_changes: list[float],
    duration: float,
    min_segment_duration: float,
    window_sec: float = 0.0,
) -> list[dict]:
    """Build speaker-less segments from scene changes (motion strategy).

    No scene changes -> one segment covering the whole video. Scenes shorter
    than ``min_segment_duration`` are merged into a neighbour so motion
    sampling always has a usable window. ``window_sec`` > 0 further splits
    each scene into fixed windows so the crop can move inside one scene.
    """
    boundaries = [0.0]
    for change in scene_changes:
        change = float(change)
        if 0.0 < change < duration:
            boundaries.append(change)
    boundaries.append(float(duration))

    merged: list[list[float]] = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        if merged and (end - start) < min_segment_duration:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    if len(merged) > 1 and (merged[0][1] - merged[0][0]) < min_segment_duration:
        merged[1][0] = merged[0][0]
        merged.pop(0)

    if window_sec <= 0:
        return [
            {"speakers": [], "start_time": start, "end_time": end}
            for start, end in merged
        ]

    windows: list[dict] = []
    for start, end in merged:
        cursor = start
        while cursor < end:
            window_end = min(end, cursor + window_sec)
            # Avoid a tiny tail window; extend it to the scene end.
            if end - window_end < min_segment_duration:
                window_end = end
            windows.append({"speakers": [], "start_time": cursor, "end_time": window_end})
            cursor = window_end
    return windows


def resize(
    video_file_path: str,
    pyannote_auth_token: str,
    aspect_ratio: tuple[int, int] = (9, 16),
    min_segment_duration: float = 1.5,
    samples_per_segment: int = 13,
    face_detect_width: int = 960,
    face_detect_margin: int = 20,
    face_detect_post_process: bool = False,
    n_face_detect_batches: int = 8,
    min_scene_duration: float = 0.25,
    scene_merge_threshold: float = 0.25,
    time_precision: int = 6,
    device: str = None,
    roi_strategy: str = "face",
    motion_center_penalty: float = 0.25,
    motion_edge_margin_frac: float = 0.0,
    motion_window_sec: float = 0.0,
    motion_tracking: bool = False,
) -> Crops:
    """
    Resizes a video to a specified aspect ratio, with default being 9:16. It involves
    speaker diarization, scene detection, and face detection for resizing.

    Parameters
    ----------
    video_file_path: str
        Absolute path to the video file.
    pyannote_auth_token: str
        Authentication token for Pyannote, obtained from HuggingFace.
    aspect_ratio: tuple[int, int] (width, height), default (9, 16)
        The target aspect ratio for resizing the video.
    min_segment_duration: float
        The minimum duration in seconds for a diarized speaker segment to be considered.
    samples_per_segment: int
        The number of samples to take per speaker segment for face detection.
    face_detect_width: int
        The width in pixels to which the video will be downscaled for face detection.
    face_detect_margin: int
        Margin around detected faces, used in the MTCNN face detector.
    face_detect_post_process: bool
        If set to True, post-processing is applied to the face detection output to make
        it appear more natural.
    n_face_detect_batches: int
        Number of batches for processing face detection when using GPUs.
    min_scene_duration: float
        Minimum duration in seconds for a scene to be considered during scene detection.
    scene_merge_threshold: float
        Threshold in seconds for merging scene changes with speaker segments.
    time_precision: int
        Precision (number of decimal places) for start and end times in diarization.
    device: str
        PyTorch device to perform computations on. Ex: 'cpu', 'cuda'. Default is None
        (auto detects the correct device)
    roi_strategy: str
        ``face`` (default, original behaviour) uses pyannote diarization +
        MTCNN face detection. ``motion`` skips both: segments come from scene
        changes and the ROI follows frame motion (gameplay). ``pyannote_auth_token``
        is ignored for ``motion``.
    motion_center_penalty: float
        Penalty for windows far from the frame center (motion only).
    motion_edge_margin_frac: float
        Fraction of each frame edge ignored by motion (HUD/facecam/borders).
    motion_window_sec: float
        Split each scene into fixed windows of this duration (0 = scene only).
    motion_tracking: bool
        Follow the dominant connected motion component instead of the
        maximum-energy window.

    Returns
    -------
    Crops
        An object containing information about the resized video
    """
    if roi_strategy not in ROI_STRATEGIES:
        raise ValueError(
            "roi_strategy must be one of {}, got {!r}".format(ROI_STRATEGIES, roi_strategy)
        )

    media = AudioVideoFile(video_file_path)
    if roi_strategy == "face":
        # Same assertion order as the original face flow (audio, then video).
        media.assert_has_audio_stream()
    media.assert_has_video_stream()

    if roi_strategy == "face":
        logging.debug("DIARIZING VIDEO ({})".format(media.get_filename()))
        # Lazy import: the motion path must not load pyannote at all.
        from clipsai.diarize.pyannote import PyannoteDiarizer

        diarizer = PyannoteDiarizer(auth_token=pyannote_auth_token, device=device)
        speaker_segments = diarizer.diarize(media, min_segment_duration, time_precision)
    else:
        speaker_segments = None

    logging.debug("DETECTING SCENES IN VIDEO ({})".format(media.get_filename()))
    scene_changes = detect_scenes(media, min_scene_duration)

    if roi_strategy == "motion":
        speaker_segments = _motion_segments(
            scene_changes,
            media.get_duration(),
            min_segment_duration,
            window_sec=motion_window_sec,
        )

    logging.debug("RESIZING VIDEO) ({})".format(media.get_filename()))
    resizer = Resizer(
        face_detect_margin=face_detect_margin,
        face_detect_post_process=face_detect_post_process,
        device=device,
        roi_strategy=roi_strategy,
        motion_center_penalty=motion_center_penalty,
        motion_edge_margin_frac=motion_edge_margin_frac,
        motion_tracking=motion_tracking,
    )
    crops = resizer.resize(
        video_file=media,
        speaker_segments=speaker_segments,
        scene_changes=scene_changes,
        aspect_ratio=aspect_ratio,
        samples_per_segment=samples_per_segment,
        face_detect_width=face_detect_width,
        n_face_detect_batches=n_face_detect_batches,
        scene_merge_threshold=scene_merge_threshold,
    )
    resizer.cleanup()

    return crops
