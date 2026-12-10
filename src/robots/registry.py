from robots.a1 import A1Terrain
from robots.a2 import A2Terrain
from robots.anymal_c import AnymalCTerrain
from robots.b2 import B2Terrain
from robots.barkour import BarkourTerrain
from robots.go1 import Go1Terrain
from robots.go2 import Go2Terrain
from robots.lite3 import Lite3Terrain
from robots.spot import SpotTerrain
from robots.terrain import TerrainRobot

# keyed by `Robot` value; Wojtek is not a Playground robot
TERRAIN_ROBOTS: dict[str, type[TerrainRobot]] = {
    "go1": Go1Terrain,
    "barkour": BarkourTerrain,
    "spot": SpotTerrain,
    "go2": Go2Terrain,
    "lite3": Lite3Terrain,
    "anymal_c": AnymalCTerrain,
    "a1": A1Terrain,
    "a2": A2Terrain,
    "b2": B2Terrain,
}
