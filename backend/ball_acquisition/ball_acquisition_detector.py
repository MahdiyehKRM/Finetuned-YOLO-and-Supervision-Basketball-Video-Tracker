"""
Ball possession detection for basketball game analysis.

This module provides functionality to detect which player has possession of the
basketball by analyzing spatial relationships between player and ball bounding boxes.
"""

import sys
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

sys.path.append('../')
from utils.bbox_utils import measure_distance, get_center_of_bbox


class PossessionStrategy(Enum):
    """Strategy for determining possession priority."""
    CONTAINMENT_FIRST = "containment_first"
    DISTANCE_FIRST = "distance_first"
    HYBRID = "hybrid"


@dataclass
class PossessionCandidate:
    """Represents a candidate for ball possession."""
    player_id: int
    distance: float
    containment: float
    
    def score(self, strategy: PossessionStrategy) -> float:
        """Calculate possession score based on strategy."""
        if strategy == PossessionStrategy.CONTAINMENT_FIRST:
            return self.containment * 1000 - self.distance
        elif strategy == PossessionStrategy.DISTANCE_FIRST:
            return -self.distance
        else:  # HYBRID
            return (self.containment * 0.7 + (1.0 / (self.distance + 1)) * 0.3)


class BallAcquisitionDetector:
    """
    Detects ball acquisition by players in a basketball game.

    This class determines which player is most likely in possession of the ball
    by analyzing bounding boxes for both the ball and the players. It combines
    distance measurements between the ball and key points of each player's bounding
    box with containment ratios of the ball within a player's bounding box.
    """

    def __init__(
        self,
        possession_threshold: float = 50.0,
        min_frames: int = 11,
        containment_threshold: float = 0.8,
        strategy: PossessionStrategy = PossessionStrategy.CONTAINMENT_FIRST,
        enable_smoothing: bool = True
    ):
        """
        Initialize the BallAcquisitionDetector with configurable thresholds.

        Args:
            possession_threshold: Maximum distance (in pixels) at which a player
                can be considered to have the ball if containment is insufficient.
            min_frames: Minimum number of consecutive frames required for a player
                to be considered in possession of the ball.
            containment_threshold: Containment ratio above which a player is
                considered to hold the ball without requiring distance checking.
            strategy: Strategy for determining possession priority.
            enable_smoothing: Whether to apply temporal smoothing to possession.
        """
        if possession_threshold <= 0:
            raise ValueError("possession_threshold must be positive")
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1")
        if not 0 <= containment_threshold <= 1:
            raise ValueError("containment_threshold must be between 0 and 1")
            
        self.possession_threshold = possession_threshold
        self.min_frames = min_frames
        self.containment_threshold = containment_threshold
        self.strategy = strategy
        self.enable_smoothing = enable_smoothing

    @staticmethod
    def _validate_bbox(bbox: Tuple[float, float, float, float]) -> bool:
        """Validate that a bounding box is properly formed."""
        if len(bbox) != 4:
            return False
        x1, y1, x2, y2 = bbox
        return x2 > x1 and y2 > y1

    def get_key_basketball_player_assignment_points(
        self,
        player_bbox: Tuple[float, float, float, float],
        ball_center: Tuple[float, float]
    ) -> List[Tuple[float, float]]:
        """
        Compute a list of key points around a player's bounding box.

        Key points are used to measure distance to the ball more accurately than
        using just the center of the bounding box. Points include box corners,
        edge midpoints, and dynamic points aligned with the ball's position.

        Args:
            player_bbox: A bounding box in the format (x1, y1, x2, y2).
            ball_center: The (x, y) coordinates of the ball center.

        Returns:
            A list of (x, y) coordinates representing key points around the
            bounding box.
        """
        ball_center_x, ball_center_y = ball_center
        x1, y1, x2, y2 = player_bbox
        width = x2 - x1
        height = y2 - y1

        # Pre-calculate common values
        mid_x = x1 + width / 2
        mid_y = y1 + height / 2
        third_height = height / 3

        output_points = []

        # Add dynamic points aligned with ball position
        if y1 < ball_center_y < y2:
            output_points.extend([(x1, ball_center_y), (x2, ball_center_y)])

        if x1 < ball_center_x < x2:
            output_points.extend([(ball_center_x, y1), (ball_center_x, y2)])

        # Add standard reference points (optimized order: likely closest first)
        output_points.extend([
            (mid_x, mid_y),              # center point (most likely)
            (mid_x, y1 + third_height),  # mid-top center
            (mid_x, y1),                 # top center
            (mid_x, y2),                 # bottom center
            (x1, mid_y),                 # center left
            (x2, mid_y),                 # center right
            (x1, y1),                    # top left
            (x2, y1),                    # top right
            (x1, y2),                    # bottom left
            (x2, y2),                    # bottom right
        ])

        return output_points

    def calculate_ball_containment_ratio(
        self,
        player_bbox: Tuple[float, float, float, float],
        ball_bbox: Tuple[float, float, float, float]
    ) -> float:
        """
        Calculate how much of the ball is contained within a player's bounding box.

        This is computed as the ratio of the intersection of the bounding boxes
        to the area of the ball's bounding box.

        Args:
            player_bbox: The player's bounding box (x1, y1, x2, y2).
            ball_bbox: The ball's bounding box (x1, y1, x2, y2).

        Returns:
            A value between 0.0 and 1.0 indicating what fraction of the ball
            is inside the player's bounding box.
        """
        px1, py1, px2, py2 = player_bbox
        bx1, by1, bx2, by2 = ball_bbox

        # Calculate intersection coordinates
        intersection_x1 = max(px1, bx1)
        intersection_y1 = max(py1, by1)
        intersection_x2 = min(px2, bx2)
        intersection_y2 = min(py2, by2)

        # Check if there's no intersection
        if intersection_x2 <= intersection_x1 or intersection_y2 <= intersection_y1:
            return 0.0

        intersection_area = (intersection_x2 - intersection_x1) * (intersection_y2 - intersection_y1)
        ball_area = (bx2 - bx1) * (by2 - by1)

        # Avoid division by zero
        if ball_area <= 0:
            return 0.0

        return min(intersection_area / ball_area, 1.0)

    def find_minimum_distance_to_ball(
        self,
        ball_center: Tuple[float, float],
        player_bbox: Tuple[float, float, float, float]
    ) -> float:
        """
        Compute the minimum distance from any key point on a player's bounding box
        to the center of the ball.

        Args:
            ball_center: (x, y) coordinates of the center of the ball.
            player_bbox: A bounding box (x1, y1, x2, y2) for the player.

        Returns:
            The smallest distance from the ball center to any key point on the
            player's bounding box.
        """
        key_points = self.get_key_basketball_player_assignment_points(player_bbox, ball_center)
        
        # Early exit optimization: if any point is very close, return immediately
        min_dist = float('inf')
        for point in key_points:
            dist = measure_distance(ball_center, point)
            if dist < 1.0:  # Essentially touching
                return dist
            min_dist = min(min_dist, dist)
        
        return min_dist

    def find_best_candidate_for_possession(
        self,
        ball_center: Tuple[float, float],
        player_tracks_frame: Dict[int, Dict],
        ball_bbox: Tuple[float, float, float, float]
    ) -> Optional[int]:
        """
        Determine which player in a single frame is most likely to have the ball.

        Players who have a high containment ratio of the ball are prioritized.
        If no player has a high containment ratio, the player with the smallest
        distance to the ball that is below the possession threshold is selected.

        Args:
            ball_center: (x, y) coordinates of the ball center.
            player_tracks_frame: Mapping from player_id to info about that player,
                including a 'bbox' key with (x1, y1, x2, y2).
            ball_bbox: Bounding box for the ball (x1, y1, x2, y2).

        Returns:
            The player_id of the best candidate, or None if no suitable candidate
            is found.
        """
        if not player_tracks_frame:
            return None

        candidates: List[PossessionCandidate] = []

        for player_id, player_info in player_tracks_frame.items():
            player_bbox = player_info.get('bbox')
            if not player_bbox or not self._validate_bbox(player_bbox):
                continue

            containment = self.calculate_ball_containment_ratio(player_bbox, ball_bbox)
            min_distance = self.find_minimum_distance_to_ball(ball_center, player_bbox)

            # Filter by containment threshold or distance threshold
            if containment > self.containment_threshold or min_distance < self.possession_threshold:
                candidates.append(PossessionCandidate(player_id, min_distance, containment))

        if not candidates:
            return None

        # Find best candidate based on strategy
        best_candidate = max(candidates, key=lambda c: c.score(self.strategy))
        return best_candidate.player_id

    def _smooth_possession_transitions(
        self,
        possession_list: List[Optional[int]]
    ) -> List[Optional[int]]:
        """
        Apply temporal smoothing to reduce flickering in possession assignments.
        
        Args:
            possession_list: Raw possession assignments per frame.
            
        Returns:
            Smoothed possession list.
        """
        if not self.enable_smoothing or len(possession_list) < 3:
            return possession_list
        
        smoothed = possession_list.copy()
        
        # Fill single-frame gaps where possession briefly switches
        for i in range(1, len(smoothed) - 1):
            if (smoothed[i-1] == smoothed[i+1] and 
                smoothed[i] != smoothed[i-1] and 
                smoothed[i-1] is not None):
                smoothed[i] = smoothed[i-1]
        
        return smoothed

    def detect_ball_possession(
        self,
        player_tracks: List[Dict[int, Dict]],
        ball_tracks: List[Dict[int, Dict]]
    ) -> List[Optional[int]]:
        """
        Detect which player has the ball in each frame based on bounding box information.

        Loops through all frames, looks up ball bounding boxes and player bounding boxes,
        and uses find_best_candidate_for_possession to determine who has the ball.
        Requires a player to hold possession for at least min_frames consecutive frames
        before confirming possession.

        Args:
            player_tracks: A list of dictionaries for each frame, where each dictionary
                maps player_id to player information including 'bbox'.
            ball_tracks: A list of dictionaries for each frame, where each dictionary
                maps ball_id to ball information including 'bbox'.

        Returns:
            A list of length num_frames with the player_id who has possession,
            or None if no one is determined to have possession in that frame.
        """
        if not ball_tracks or not player_tracks:
            return []
        
        num_frames = min(len(ball_tracks), len(player_tracks))
        possession_list: List[Optional[int]] = [None] * num_frames
        consecutive_possession_count: Dict[int, int] = {}

        for frame_num in range(num_frames):
            # Get ball information for current frame
            ball_info = ball_tracks[frame_num].get(1, {})
            if not ball_info:
                consecutive_possession_count.clear()
                continue

            ball_bbox = ball_info.get('bbox')
            if not ball_bbox or not self._validate_bbox(ball_bbox):
                consecutive_possession_count.clear()
                continue

            ball_center = get_center_of_bbox(ball_bbox)

            # Find the best candidate for possession
            best_player_id = self.find_best_candidate_for_possession(
                ball_center,
                player_tracks[frame_num],
                ball_bbox
            )

            if best_player_id is not None:
                # Update consecutive possession count
                number_of_consecutive_frames = consecutive_possession_count.get(best_player_id, 0) + 1
                consecutive_possession_count = {best_player_id: number_of_consecutive_frames}

                # Confirm possession if minimum frames threshold is met
                if number_of_consecutive_frames >= self.min_frames:
                    # Backfill previous frames with this player's possession
                    start_frame = max(0, frame_num - number_of_consecutive_frames + 1)
                    for i in range(start_frame, frame_num + 1):
                        possession_list[i] = best_player_id
            else:
                consecutive_possession_count.clear()

        # Apply smoothing if enabled
        if self.enable_smoothing:
            possession_list = self._smooth_possession_transitions(possession_list)

        return possession_list

    def get_possession_statistics(
        self,
        possession_list: List[Optional[int]]
    ) -> Dict[int, Dict[str, any]]:
        """
        Calculate possession statistics for each player.
        
        Args:
            possession_list: List of possession assignments per frame.
            
        Returns:
            Dictionary mapping player_id to statistics including total frames,
            percentage, and number of possession periods.
        """
        stats = {}
        total_frames = len([p for p in possession_list if p is not None])
        
        if total_frames == 0:
            return stats
        
        for player_id in set(p for p in possession_list if p is not None):
            frames = sum(1 for p in possession_list if p == player_id)
            
            # Count possession periods
            periods = 0
            in_possession = False
            for p in possession_list:
                if p == player_id and not in_possession:
                    periods += 1
                    in_possession = True
                elif p != player_id:
                    in_possession = False
            
            stats[player_id] = {
                'total_frames': frames,
                'percentage': (frames / total_frames) * 100,
                'possession_periods': periods,
                'avg_period_length': frames / periods if periods > 0 else 0
            }
        
        return stats