import os
from utils import read_video, save_video
from trackers import (
    PlayerTracker,
    BallTracker
)
from ball_acquisition import BallAcquisitionDetector
from team_assigner import TeamAssigner
from drawers import (
    PlayerTracksDrawer,
    BallTracksDrawer,
)

def main():

    STUBS_DEFAULT_PATH = 'stubs'

    # Read Video
    video_frames, video_fps = read_video(video_path="input_videos/video_2.mp4")

    # Initialize Trackers
    player_tracker = PlayerTracker(model_path="models/player_detection.pt")
    ball_tracker = BallTracker(model_path="models/ball_detection.pt")

    # TODO: Initialize Court Keypoint Detector

    # Run Trackers
    player_tracks = player_tracker.get_object_tracks(
        frames=video_frames,
        read_from_stub=True,
        stub_path=os.path.join(STUBS_DEFAULT_PATH, 'player_track_stubs.pkl')
    )

    ball_tracks = ball_tracker.get_object_tracks(
        frames=video_frames,
        read_from_stub=True,
        stub_path=os.path.join(STUBS_DEFAULT_PATH, 'ball_track_stubs.pkl')
    )

    # Remove Wrong Ball Detections
    ball_tracks = ball_tracker.remove_wrong_detections(ball_tracks)

    # Interpolate Ball Tracks
    ball_tracks = ball_tracker.interpolate_ball_positions(ball_tracks)

    # Assign Player Teams
    team_assigner = TeamAssigner()
    player_assignment = team_assigner.get_player_teams_across_frames(
        video_frames=video_frames,
        player_tracks=player_tracks,
        read_from_stub=True,
        stub_path=os.path.join(STUBS_DEFAULT_PATH, 'player_assignment_stub.pkl')
    )

    # Ball Acquisition
    ball_acquisition_detector = BallAcquisitionDetector()
    ball_acquisition = ball_acquisition_detector.detect_ball_possession(player_tracks, ball_tracks)

    # Initialize Drawers
    player_tracks_drawer = PlayerTracksDrawer()
    ball_tracks_drawer = BallTracksDrawer()

    # Draw Object Tracks
    output_video_frames = player_tracks_drawer.draw(
        video_frames=video_frames, 
        tracks=player_tracks,
        player_assignment=player_assignment,
        ball_aquisition=ball_acquisition
    )
    output_video_frames = ball_tracks_drawer.draw(
        video_frames=output_video_frames, 
        tracks=ball_tracks
    )


    # Save Video 
    save_video(
        output_video_frames=output_video_frames, 
        output_video_path="output_videos/video_2.avi",
        fps=video_fps
    )

if __name__ == '__main__':
    main()