"""Causal route references from declared source geometry and actual head GT.

This module returns world-heading references only. The existing HeadingPI,
audited common-Yaw mapping and joint targets apply every amplitude/rate bound.
It never reads images, estimates VIO, modifies a root or advances a simulator.
"""
from collections.abc import Mapping, Sequence
from copy import deepcopy
import math

from snake_vio.motion.heading_control import GT_SOURCE, _finite, heading_config


ROUTE_SCHEMA = 'terrain_route_v1'
TRACE_SCHEMA = 'terrain_route_observations_v1'
ROUTE_KINDS = ('summit_straight', 'crater_entry', 'rock_bypass')


def _vector(value, length, name):
    if (not isinstance(value, Sequence) or isinstance(value, (str, bytes))
            or len(value) != length):
        raise ValueError(f'{name} must contain {length} finite scalars')
    return [_finite(item, name) for item in value]


def terrain_route_config(motion):
    """Validate an explicit route, preserving historical no-route policies."""
    if 'terrain_route' not in motion:
        return None
    route = motion['terrain_route']
    basic = {'schema', 'kind', 'reference_heading_rad'}
    bypass = {'obstacle', 'trigger_distance_m', 'bypass_side', 'deflection_rad',
              'side_clearance_m', 'pass_margin_m', 'min_trigger_time_s'}
    if not isinstance(route, Mapping) or set(route)-basic-bypass:
        raise ValueError('Invalid terrain_route fields')
    if route.get('schema') != ROUTE_SCHEMA or route.get('kind') not in ROUTE_KINDS:
        raise ValueError('An explicit terrain_route_v1 kind is required')
    if 'command_schedule' in motion:
        raise ValueError('A terrain route cannot also run a timed command schedule')
    cfg = heading_config(motion)
    if cfg is None:
        raise ValueError('A terrain route requires bounded GT heading feedback')
    if cfg.max_angle_rad > .10 or cfg.max_rate_rad_s > .05:
        raise ValueError('Terrain route common Yaw must remain within 0.10 rad and 0.05 rad/s')
    result = deepcopy(dict(route))
    result['reference_heading_rad'] = _finite(route.get('reference_heading_rad'), 'reference_heading_rad')
    fixed = _finite(motion['heading_feedback'].get('reference_heading_rad', 0.), 'heading reference')
    if abs(math.remainder(fixed-result['reference_heading_rad'], 2*math.pi)) > 1e-10:
        raise ValueError('Terrain route and initial heading feedback references differ')
    if route['kind'] != 'rock_bypass':
        if set(route)-basic:
            raise ValueError('Straight terrain routes cannot declare obstacle steering')
        return result
    if set(route) != basic | bypass:
        raise ValueError('Rock bypass requires its complete declared geometry and trigger policy')
    obstacle = route['obstacle']
    if (not isinstance(obstacle, Mapping) or set(obstacle) != {'id', 'bounds_world_xy_m'}
            or not isinstance(obstacle['id'], str) or not obstacle['id']):
        raise ValueError('Rock bypass requires a source obstacle id and actual world XY bounds')
    bounds = obstacle['bounds_world_xy_m']
    if not isinstance(bounds, Sequence) or len(bounds) != 2:
        raise ValueError('Obstacle bounds require minimum/maximum world XY corners')
    bounds = [_vector(row, 2, 'obstacle.bounds_world_xy_m') for row in bounds]
    if any(a >= b for a, b in zip(*bounds)):
        raise ValueError('Obstacle XY bounds must have positive extent')
    result['obstacle']['bounds_world_xy_m'] = bounds
    if route['bypass_side'] not in ('left', 'right'):
        raise ValueError('Rock bypass side must be left or right')
    for name in ('trigger_distance_m', 'deflection_rad', 'side_clearance_m', 'pass_margin_m'):
        result[name] = _finite(route[name], name)
        if result[name] <= 0:
            raise ValueError(f'{name} must be positive')
    if not 0 < result['deflection_rad'] < math.pi/2:
        raise ValueError('Bypass deflection must retain a positive forward component')
    result['min_trigger_time_s'] = _finite(route['min_trigger_time_s'], 'min_trigger_time_s')
    if result['min_trigger_time_s'] < 0:
        raise ValueError('min_trigger_time_s must be nonnegative')
    return result


class TerrainRoute:
    """Monotonic geometry-triggered state machine; timestamps are source time.

    Approach uses the declared heading. A forward obstacle within the trigger
    distance starts a declared left/right deflection. After the measured head
    clears the obstacle's side plus margin the original heading resumes. The
    route completes only when the measured head passes its far edge and margin.
    No transition uses a future pose, planned arrival time, or rendered image.
    """

    def __init__(self, config):
        self.config = deepcopy(config)
        self.phase = 'approach' if config['kind'] == 'rock_bypass' else 'straight'
        self._time = None
        self.events = []
        self.observations = 0
        angle = config['reference_heading_rad']
        self.direction = (math.cos(angle), math.sin(angle))
        self.left = (-self.direction[1], self.direction[0])
        if config['kind'] == 'rock_bypass':
            bounds = config['obstacle']['bounds_world_xy_m']
            corners = [(x, y) for x in (bounds[0][0], bounds[1][0])
                       for y in (bounds[0][1], bounds[1][1])]
            self.forward_bounds = self._project(corners, self.direction)
            self.lateral_bounds = self._project(corners, self.left)

    @staticmethod
    def _project(points, axis):
        values = [sum(a*b for a, b in zip(point, axis)) for point in points]
        return min(values), max(values)

    def observe(self, head_pose_xyzw, time_s):
        """Return an auditable reference from the immediately preceding state."""
        pose = _vector(head_pose_xyzw, 7, 'actual head_pose_xyzw')
        if not math.isclose(sum(v*v for v in pose[3:]), 1., rel_tol=0., abs_tol=1e-5):
            raise ValueError('Route head pose quaternion must be normalized')
        stamp = _finite(time_s, 'route observation time_s')
        if stamp < 0 or (self._time is not None and stamp <= self._time):
            raise ValueError('Route source timestamps must strictly increase from nonnegative time')
        forward = sum(a*b for a, b in zip(pose[:2], self.direction))
        lateral = sum(a*b for a, b in zip(pose[:2], self.left))
        event, geometry = None, None
        cfg = self.config
        if cfg['kind'] == 'rock_bypass':
            sign = 1 if cfg['bypass_side'] == 'left' else -1
            gap = self.forward_bounds[0]-forward
            side = (lateral-self.lateral_bounds[1] if sign == 1
                    else self.lateral_bounds[0]-lateral)
            corridor = self.lateral_bounds[0]-cfg['side_clearance_m'] <= lateral <= self.lateral_bounds[1]+cfg['side_clearance_m']
            geometry = {'obstacle_id': cfg['obstacle']['id'], 'forward_gap_to_near_edge_m': gap,
                'forward_distance_past_far_edge_m': forward-self.forward_bounds[1],
                'selected_side_clearance_m': side, 'head_in_expanded_approach_corridor': corridor}
            if (self.phase == 'approach' and stamp >= cfg['min_trigger_time_s']
                    and forward <= self.forward_bounds[1] and gap <= cfg['trigger_distance_m'] and corridor):
                self.phase, event = 'turn_away', 'obstacle_proximity_trigger'
            elif self.phase == 'turn_away' and side >= cfg['side_clearance_m']:
                self.phase, event = 'pass', 'side_clearance_reached'
            elif self.phase == 'pass' and forward-self.forward_bounds[1] >= cfg['pass_margin_m']:
                self.phase, event = 'complete', 'far_edge_passed'
            if event:
                self.events.append({'event': event, 'time_s': stamp, 'head_xy_m': pose[:2]})
        reference = cfg['reference_heading_rad']
        if self.phase == 'turn_away':
            reference += (1 if cfg['bypass_side'] == 'left' else -1)*cfg['deflection_rad']
        self._time = stamp
        self.observations += 1
        return {'schema': ROUTE_SCHEMA, 'kind': cfg['kind'], 'phase': self.phase,
            'observation_time_s': stamp, 'head_pose_xyzw': pose,
            'measurement_source': GT_SOURCE, 'measurement_is_imu_or_vio': False,
            'obstacle_source': 'Predeclared original terrain asset geometry; not image perception',
            'forward_coordinate_m': forward, 'lateral_coordinate_m': lateral,
            'reference_heading_rad': reference, 'active': True,
            'event': event, 'obstacle_geometry': geometry}

    def snapshot(self):
        return {'kind': self.config['kind'], 'phase': self.phase, 'observation_time_s': self._time,
                'observation_count': self.observations, 'events': deepcopy(self.events)}
