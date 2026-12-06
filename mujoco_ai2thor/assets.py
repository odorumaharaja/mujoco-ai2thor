"""Rich AI2-THOR-compatible 3D asset catalog for MuJoCo MJCF scenes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class AssetTemplate:
    """Definition of an AI2-THOR object type and its physical/semantic properties."""

    object_type: str
    shape: str  # "box", "sphere", "cylinder", "apple", "mug", "bowl", "bottle", "laptop", "plant", "chair", "lamp", "bed", "sofa", "table", "counter", "toilet", "tv", "utensil"
    half_size: Tuple[float, float, float]  # (hx, hy, hz) bounding half-extents in MuJoCo meters
    rgba: str
    mass: float = 0.5
    salient_materials: Tuple[str, ...] = ("Plastic",)
    pickupable: bool = False
    openable: bool = False
    toggleable: bool = False
    receptacle: bool = False
    sliceable: bool = False
    cookable: bool = False
    breakable: bool = False
    dirtyable: bool = False
    can_fill_with_liquid: bool = False
    moveable: bool = False


ASSET_CATALOG: Dict[str, AssetTemplate] = {
    # --- Kitchen Pickupable / Food ---
    "Apple": AssetTemplate("Apple", "apple", (0.055, 0.055, 0.055), "0.85 0.12 0.12 1", 0.18, ("Food",), pickupable=True, sliceable=True, cookable=True),
    "Tomato": AssetTemplate("Tomato", "apple", (0.05, 0.05, 0.048), "0.90 0.20 0.12 1", 0.15, ("Food",), pickupable=True, sliceable=True),
    "Lettuce": AssetTemplate("Lettuce", "sphere", (0.075, 0.075, 0.075), "0.25 0.72 0.22 1", 0.30, ("Food",), pickupable=True, sliceable=True),
    "Potato": AssetTemplate("Potato", "sphere", (0.055, 0.045, 0.04), "0.68 0.52 0.32 1", 0.20, ("Food",), pickupable=True, sliceable=True, cookable=True),
    "Bread": AssetTemplate("Bread", "box", (0.09, 0.06, 0.05), "0.78 0.56 0.30 1", 0.40, ("Food",), pickupable=True, sliceable=True, cookable=True),
    "Egg": AssetTemplate("Egg", "sphere", (0.03, 0.03, 0.04), "0.96 0.94 0.88 1", 0.06, ("Food",), pickupable=True, breakable=True, cookable=True),
    # --- Kitchen Utensils & Cookware ---
    "Knife": AssetTemplate("Knife", "utensil", (0.015, 0.11, 0.01), "0.78 0.80 0.84 1", 0.12, ("Metal",), pickupable=True),
    "Fork": AssetTemplate("Fork", "utensil", (0.012, 0.095, 0.008), "0.82 0.84 0.86 1", 0.08, ("Metal",), pickupable=True),
    "Spoon": AssetTemplate("Spoon", "utensil", (0.015, 0.095, 0.008), "0.82 0.84 0.86 1", 0.08, ("Metal",), pickupable=True),
    "Pot": AssetTemplate("Pot", "mug", (0.10, 0.10, 0.07), "0.65 0.67 0.70 1", 1.2, ("Metal",), pickupable=True, receptacle=True, dirtyable=True, can_fill_with_liquid=True),
    "Pan": AssetTemplate("Pan", "utensil", (0.12, 0.12, 0.025), "0.25 0.25 0.28 1", 1.0, ("Metal",), pickupable=True, receptacle=True, dirtyable=True),
    "Kettle": AssetTemplate("Kettle", "mug", (0.08, 0.08, 0.09), "0.75 0.78 0.82 1", 0.8, ("Metal",), pickupable=True, can_fill_with_liquid=True),
    "Mug": AssetTemplate("Mug", "mug", (0.045, 0.045, 0.055), "0.15 0.45 0.82 1", 0.25, ("Ceramic",), pickupable=True, breakable=True, dirtyable=True, can_fill_with_liquid=True),
    "Cup": AssetTemplate("Cup", "cylinder", (0.04, 0.04, 0.055), "0.92 0.45 0.35 1", 0.20, ("Ceramic",), pickupable=True, breakable=True, dirtyable=True, can_fill_with_liquid=True),
    "Bowl": AssetTemplate("Bowl", "bowl", (0.09, 0.09, 0.04), "0.95 0.95 0.90 1", 0.35, ("Ceramic",), pickupable=True, receptacle=True, breakable=True, dirtyable=True, can_fill_with_liquid=True),
    "Plate": AssetTemplate("Plate", "box", (0.11, 0.11, 0.015), "0.96 0.96 0.96 1", 0.30, ("Ceramic",), pickupable=True, receptacle=True, breakable=True, dirtyable=True),
    "Bottle": AssetTemplate("Bottle", "bottle", (0.04, 0.04, 0.10), "0.15 0.72 0.35 1", 0.40, ("Glass",), pickupable=True, breakable=True, can_fill_with_liquid=True),
    "WineBottle": AssetTemplate("WineBottle", "bottle", (0.042, 0.042, 0.13), "0.12 0.35 0.15 1", 0.65, ("Glass",), pickupable=True, breakable=True, can_fill_with_liquid=True),
    "SaltShaker": AssetTemplate("SaltShaker", "cylinder", (0.025, 0.025, 0.045), "0.90 0.90 0.92 1", 0.12, ("Glass",), pickupable=True),
    "PepperShaker": AssetTemplate("PepperShaker", "cylinder", (0.025, 0.025, 0.045), "0.22 0.22 0.24 1", 0.12, ("Glass",), pickupable=True),
    # --- Living Room / Bedroom / General Pickupable ---
    "Book": AssetTemplate("Book", "box", (0.11, 0.08, 0.02), "0.72 0.18 0.18 1", 0.40, ("Paper",), pickupable=True, openable=True),
    "Newspaper": AssetTemplate("Newspaper", "box", (0.14, 0.10, 0.01), "0.86 0.85 0.80 1", 0.15, ("Paper",), pickupable=True),
    "Box": AssetTemplate("Box", "box", (0.09, 0.09, 0.06), "0.76 0.60 0.35 1", 0.35, ("Cardboard",), pickupable=True, openable=True, receptacle=True),
    "Laptop": AssetTemplate("Laptop", "laptop", (0.16, 0.11, 0.02), "0.35 0.37 0.40 1", 1.4, ("Metal", "Plastic"), pickupable=True, openable=True, toggleable=True),
    "CellPhone": AssetTemplate("CellPhone", "box", (0.038, 0.075, 0.006), "0.15 0.15 0.18 1", 0.18, ("Metal", "Glass"), pickupable=True, toggleable=True),
    "RemoteControl": AssetTemplate("RemoteControl", "box", (0.025, 0.085, 0.012), "0.18 0.18 0.20 1", 0.15, ("Plastic",), pickupable=True),
    "KeyChain": AssetTemplate("KeyChain", "box", (0.03, 0.04, 0.008), "0.82 0.72 0.25 1", 0.06, ("Metal",), pickupable=True),
    "AlarmClock": AssetTemplate("AlarmClock", "box", (0.055, 0.035, 0.05), "0.22 0.24 0.28 1", 0.28, ("Plastic",), pickupable=True),
    "Pen": AssetTemplate("Pen", "cylinder", (0.008, 0.008, 0.065), "0.10 0.10 0.12 1", 0.03, ("Plastic",), pickupable=True),
    "Pencil": AssetTemplate("Pencil", "cylinder", (0.007, 0.007, 0.07), "0.92 0.75 0.15 1", 0.02, ("Wood",), pickupable=True),
    "Pillow": AssetTemplate("Pillow", "box", (0.18, 0.14, 0.06), "0.92 0.90 0.85 1", 0.45, ("Fabric",), pickupable=True),
    "Cloth": AssetTemplate("Cloth", "box", (0.12, 0.10, 0.012), "0.45 0.65 0.82 1", 0.15, ("Fabric",), pickupable=True, dirtyable=True),
    "Vase": AssetTemplate("Vase", "bottle", (0.055, 0.055, 0.12), "0.30 0.55 0.72 1", 0.60, ("Ceramic",), pickupable=True, breakable=True),
    "Statue": AssetTemplate("Statue", "cylinder", (0.05, 0.05, 0.11), "0.78 0.72 0.58 1", 0.90, ("Stone",), pickupable=True, breakable=True),
    "Candle": AssetTemplate("Candle", "cylinder", (0.03, 0.03, 0.05), "0.96 0.92 0.78 1", 0.20, ("Wax",), pickupable=True, toggleable=True),
    "Basketball": AssetTemplate("Basketball", "sphere", (0.115, 0.115, 0.115), "0.88 0.42 0.12 1", 0.62, ("Rubber",), pickupable=True),
    "BaseballBat": AssetTemplate("BaseballBat", "cylinder", (0.03, 0.03, 0.35), "0.62 0.42 0.22 1", 0.90, ("Wood",), pickupable=True),
    "WateringCan": AssetTemplate("WateringCan", "mug", (0.08, 0.08, 0.09), "0.25 0.62 0.35 1", 0.55, ("Plastic",), pickupable=True, can_fill_with_liquid=True),
    # --- Bathroom Pickupable ---
    "SoapBottle": AssetTemplate("SoapBottle", "bottle", (0.038, 0.038, 0.085), "0.85 0.92 0.96 1", 0.35, ("Plastic",), pickupable=True),
    "SprayBottle": AssetTemplate("SprayBottle", "bottle", (0.04, 0.04, 0.10), "0.22 0.72 0.85 1", 0.35, ("Plastic",), pickupable=True),
    "SoapBar": AssetTemplate("SoapBar", "box", (0.045, 0.03, 0.015), "0.95 0.82 0.85 1", 0.12, ("Soap",), pickupable=True),
    "ToiletPaper": AssetTemplate("ToiletPaper", "cylinder", (0.055, 0.055, 0.055), "0.97 0.97 0.97 1", 0.15, ("Paper",), pickupable=True),
    "Towel": AssetTemplate("Towel", "box", (0.14, 0.10, 0.025), "0.82 0.88 0.94 1", 0.30, ("Fabric",), pickupable=True),
    "Plunger": AssetTemplate("Plunger", "cylinder", (0.06, 0.06, 0.22), "0.55 0.22 0.18 1", 0.45, ("Rubber", "Wood"), pickupable=True),
    "ScrubBrush": AssetTemplate("ScrubBrush", "box", (0.04, 0.08, 0.025), "0.25 0.55 0.78 1", 0.18, ("Plastic",), pickupable=True),
    # --- Static / Furniture / Appliances / Receptacles ---
    "CounterTop": AssetTemplate("CounterTop", "counter", (0.90, 0.40, 0.42), "0.85 0.85 0.82 1", 50.0, ("Stone",), receptacle=True),
    "DiningTable": AssetTemplate("DiningTable", "table", (0.60, 0.45, 0.375), "0.58 0.38 0.22 1", 25.0, ("Wood",), receptacle=True),
    "CoffeeTable": AssetTemplate("CoffeeTable", "table", (0.60, 0.36, 0.22), "0.52 0.34 0.18 1", 15.0, ("Wood",), receptacle=True),
    "SideTable": AssetTemplate("SideTable", "table", (0.28, 0.28, 0.28), "0.55 0.37 0.20 1", 8.0, ("Wood",), receptacle=True),
    "Desk": AssetTemplate("Desk", "table", (0.65, 0.38, 0.37), "0.58 0.40 0.22 1", 20.0, ("Wood",), receptacle=True),
    "Dresser": AssetTemplate("Dresser", "box", (0.50, 0.28, 0.42), "0.50 0.34 0.20 1", 30.0, ("Wood",), receptacle=True),
    "TVStand": AssetTemplate("TVStand", "box", (0.65, 0.25, 0.25), "0.30 0.22 0.16 1", 20.0, ("Wood",), receptacle=True),
    "Television": AssetTemplate("Television", "tv", (0.48, 0.04, 0.28), "0.10 0.10 0.12 1", 8.0, ("Metal", "Glass"), toggleable=True),
    "Sofa": AssetTemplate("Sofa", "sofa", (1.0, 0.45, 0.25), "0.32 0.42 0.56 1", 40.0, ("Fabric",), receptacle=True),
    "ArmChair": AssetTemplate("ArmChair", "sofa", (0.42, 0.42, 0.25), "0.45 0.35 0.30 1", 18.0, ("Fabric",), receptacle=True),
    "Chair": AssetTemplate("Chair", "chair", (0.22, 0.22, 0.23), "0.55 0.38 0.22 1", 5.0, ("Wood",), moveable=True, receptacle=True),
    "Stool": AssetTemplate("Stool", "stool", (0.18, 0.18, 0.30), "0.18 0.18 0.20 1", 4.0, ("Wood", "Metal"), moveable=True, receptacle=True),
    "Dishwasher": AssetTemplate("Dishwasher", "box", (0.30, 0.30, 0.42), "0.82 0.84 0.86 1", 40.0, ("Metal",), openable=True, receptacle=True),
    "Door": AssetTemplate("Door", "door", (0.45, 0.04, 1.05), "0.35 0.22 0.14 1", 25.0, ("Wood",), openable=True),
    "Bed": AssetTemplate("Bed", "bed", (0.75, 0.95, 0.25), "0.82 0.82 0.88 1", 50.0, ("Fabric", "Wood"), receptacle=True, dirtyable=True),
    "HousePlant": AssetTemplate("HousePlant", "plant", (0.14, 0.14, 0.25), "0.20 0.58 0.24 1", 3.0, ("Plastic",), moveable=True),
    "FloorLamp": AssetTemplate("FloorLamp", "lamp", (0.14, 0.14, 0.75), "0.90 0.82 0.55 1", 4.0, ("Metal",), toggleable=True),
    "DeskLamp": AssetTemplate("DeskLamp", "lamp", (0.08, 0.08, 0.16), "0.95 0.88 0.45 1", 1.5, ("Metal",), toggleable=True),
    "GarbageCan": AssetTemplate("GarbageCan", "mug", (0.14, 0.14, 0.20), "0.40 0.42 0.45 1", 2.0, ("Plastic",), receptacle=True),
    "Toaster": AssetTemplate("Toaster", "box", (0.12, 0.09, 0.09), "0.78 0.80 0.82 1", 1.5, ("Metal",), toggleable=True, receptacle=True),
    "CoffeeMachine": AssetTemplate("CoffeeMachine", "box", (0.12, 0.13, 0.16), "0.18 0.18 0.20 1", 2.5, ("Plastic", "Metal"), toggleable=True, receptacle=True),
    "Microwave": AssetTemplate("Microwave", "box", (0.24, 0.18, 0.16), "0.25 0.25 0.28 1", 8.0, ("Metal", "Glass"), toggleable=True, openable=True, receptacle=True),
    "Sink": AssetTemplate("Sink", "box", (0.30, 0.24, 0.08), "0.88 0.90 0.92 1", 10.0, ("Ceramic",), receptacle=True, toggleable=True),
    "Toilet": AssetTemplate("Toilet", "toilet", (0.22, 0.28, 0.22), "0.95 0.95 0.96 1", 25.0, ("Ceramic",), openable=True, receptacle=True),
    "Bathtub": AssetTemplate("Bathtub", "box", (0.42, 0.80, 0.25), "0.94 0.95 0.96 1", 45.0, ("Ceramic",), receptacle=True),
    "Cabinet": AssetTemplate("Cabinet", "box", (0.35, 0.30, 0.38), "0.80 0.80 0.78 1", 15.0, ("Wood",), openable=True, receptacle=True),
    "Drawer": AssetTemplate("Drawer", "box", (0.32, 0.25, 0.12), "0.75 0.75 0.72 1", 5.0, ("Wood",), openable=True, receptacle=True),
    "Fridge": AssetTemplate("Fridge", "fridge", (0.40, 0.40, 0.90), "0.88 0.90 0.92 1", 80.0, ("Metal",), openable=True, receptacle=True),
    "Window": AssetTemplate("Window", "box", (0.50, 0.04, 0.55), "0.75 0.88 0.95 1", 10.0, ("Glass",)),
    # --- Additional Canonical iTHOR Fixtures, Appliances & Utensils ---
    "SinkBasin": AssetTemplate("SinkBasin", "box", (0.26, 0.20, 0.05), "0.80 0.84 0.88 1", 8.0, ("Ceramic",), receptacle=True, can_fill_with_liquid=True),
    "Faucet": AssetTemplate("Faucet", "cylinder", (0.025, 0.025, 0.12), "0.75 0.78 0.82 1", 1.0, ("Metal",), toggleable=True),
    "StoveBurner": AssetTemplate("StoveBurner", "cylinder", (0.10, 0.10, 0.015), "0.18 0.18 0.20 1", 2.0, ("Metal",), toggleable=True, receptacle=True),
    "StoveKnob": AssetTemplate("StoveKnob", "cylinder", (0.02, 0.02, 0.015), "0.25 0.25 0.28 1", 0.1, ("Plastic",), toggleable=True),
    "LightSwitch": AssetTemplate("LightSwitch", "box", (0.04, 0.015, 0.06), "0.95 0.95 0.92 1", 0.1, ("Plastic",), toggleable=True),
    "ButterKnife": AssetTemplate("ButterKnife", "utensil", (0.012, 0.095, 0.008), "0.80 0.82 0.85 1", 0.08, ("Metal",), pickupable=True),
    "Spatula": AssetTemplate("Spatula", "utensil", (0.03, 0.13, 0.008), "0.22 0.22 0.25 1", 0.12, ("Metal", "Plastic"), pickupable=True),
    "Ladle": AssetTemplate("Ladle", "utensil", (0.035, 0.13, 0.015), "0.75 0.78 0.80 1", 0.14, ("Metal",), pickupable=True),
    "DishSponge": AssetTemplate("DishSponge", "box", (0.045, 0.03, 0.015), "0.92 0.82 0.18 1", 0.05, ("Sponge",), pickupable=True, dirtyable=True),
    "PaperTowelRoll": AssetTemplate("PaperTowelRoll", "cylinder", (0.06, 0.06, 0.13), "0.96 0.96 0.95 1", 0.22, ("Paper",), pickupable=True),
    "ShelvingUnit": AssetTemplate("ShelvingUnit", "box", (0.45, 0.20, 0.75), "0.55 0.38 0.22 1", 18.0, ("Wood",), receptacle=True),
    "Stove": AssetTemplate("Stove", "stove", (0.40, 0.36, 0.45), "0.78 0.80 0.82 1", 55.0, ("Metal",), receptacle=True),
    "CreditCard": AssetTemplate("CreditCard", "box", (0.042, 0.027, 0.002), "0.18 0.45 0.78 1", 0.01, ("Plastic",), pickupable=True),
    "Watch": AssetTemplate("Watch", "cylinder", (0.02, 0.02, 0.008), "0.35 0.35 0.38 1", 0.06, ("Metal",), pickupable=True),
    "TissueBox": AssetTemplate("TissueBox", "box", (0.11, 0.06, 0.05), "0.90 0.92 0.95 1", 0.25, ("Cardboard", "Paper"), pickupable=True),
    "HandTowel": AssetTemplate("HandTowel", "box", (0.10, 0.08, 0.015), "0.85 0.90 0.95 1", 0.15, ("Fabric",), pickupable=True),
    "Mirror": AssetTemplate("Mirror", "box", (0.35, 0.02, 0.45), "0.78 0.86 0.92 1", 5.0, ("Glass",), breakable=True),
    "Shelf": AssetTemplate("Shelf", "box", (0.45, 0.18, 0.02), "0.55 0.38 0.22 1", 8.0, ("Wood",), receptacle=True),
    "Ottoman": AssetTemplate("Ottoman", "box", (0.30, 0.30, 0.20), "0.42 0.38 0.35 1", 8.0, ("Fabric",), receptacle=True),
    # --- Sliced / Cracked Derived Objects ---
    "AppleSliced": AssetTemplate("AppleSliced", "sphere", (0.032, 0.032, 0.032), "0.92 0.28 0.22 1", 0.06, ("Food",), pickupable=True, cookable=True),
    "TomatoSliced": AssetTemplate("TomatoSliced", "cylinder", (0.04, 0.04, 0.012), "0.90 0.20 0.12 1", 0.05, ("Food",), pickupable=True),
    "LettuceSliced": AssetTemplate("LettuceSliced", "box", (0.045, 0.045, 0.015), "0.25 0.72 0.22 1", 0.08, ("Food",), pickupable=True),
    "PotatoSliced": AssetTemplate("PotatoSliced", "cylinder", (0.035, 0.035, 0.012), "0.78 0.64 0.40 1", 0.06, ("Food",), pickupable=True, cookable=True),
    "BreadSliced": AssetTemplate("BreadSliced", "box", (0.055, 0.055, 0.012), "0.85 0.68 0.42 1", 0.08, ("Food",), pickupable=True, cookable=True),
    "EggCracked": AssetTemplate("EggCracked", "cylinder", (0.04, 0.04, 0.008), "0.98 0.82 0.18 1", 0.05, ("Food",), pickupable=True, cookable=True),
}


def build_asset_geoms(
    worldbody: ET.Element,
    template: AssetTemplate,
    body_name: str,
    pos: Tuple[float, float, float],
    freejoint: bool = False,
    half_size_override: Optional[Tuple[float, float, float]] = None,
) -> Tuple[ET.Element, List[str]]:
    """Create a multi-geom MuJoCo body for an AssetTemplate and return (body_el, geom_names)."""
    body = ET.SubElement(worldbody, "body", name=body_name, pos=f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}")
    if freejoint:
        ET.SubElement(body, "freejoint", name=f"{body_name}_fj")

    hx, hy, hz = half_size_override if half_size_override is not None else template.half_size
    geom_names: List[str] = []

    def add_geom(suffix: str, gtype: str, size: str, rgba: str, gpos: Optional[str] = None, mass_val: Optional[float] = None) -> None:
        gname = f"{body_name}_{suffix}" if suffix else f"{body_name}_geom"
        attrs: Dict[str, str] = {"name": gname, "type": gtype, "size": size, "rgba": rgba}
        if gpos:
            attrs["pos"] = gpos
        if freejoint and mass_val is not None:
            attrs["mass"] = f"{mass_val:.4f}"
            attrs["friction"] = "0.85 0.01 0.001"
        ET.SubElement(body, "geom", **attrs)
        geom_names.append(gname)

    shape = template.shape
    if shape == "apple":
        add_geom("geom", "sphere", f"{hx:.4f}", template.rgba, mass_val=template.mass * 0.95)
        add_geom("stem", "cylinder", f"0.004 {hz * 0.25:.4f}", "0.38 0.24 0.12 1", gpos=f"0 0 {hz * 1.05:.4f}", mass_val=template.mass * 0.05)
    elif shape == "mug":
        add_geom("geom", "cylinder", f"{hx:.4f} {hz:.4f}", template.rgba, mass_val=template.mass * 0.85)
        add_geom("handle", "box", f"0.008 {hx * 0.4:.4f} {hz * 0.55:.4f}", template.rgba, gpos=f"{hx + 0.012:.4f} 0 0", mass_val=template.mass * 0.15)
    elif shape == "bottle":
        add_geom("geom", "cylinder", f"{hx:.4f} {hz * 0.72:.4f}", template.rgba, gpos=f"0 0 {-hz * 0.2:.4f}", mass_val=template.mass * 0.8)
        add_geom("neck", "cylinder", f"{hx * 0.45:.4f} {hz * 0.28:.4f}", template.rgba, gpos=f"0 0 {hz * 0.72:.4f}", mass_val=template.mass * 0.2)
    elif shape == "bowl":
        add_geom("geom", "cylinder", f"{hx:.4f} {hz:.4f}", template.rgba, mass_val=template.mass)
    elif shape == "laptop":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz * 0.45:.4f}", template.rgba, mass_val=template.mass * 0.6)
        add_geom("screen", "box", f"{hx:.4f} 0.006 {hy * 0.9:.4f}", "0.18 0.20 0.24 1", gpos=f"0 {hy * 0.92:.4f} {hy * 0.85:.4f}", mass_val=template.mass * 0.4)
    elif shape == "plant":
        add_geom("pot", "cylinder", f"{hx * 0.75:.4f} {hz * 0.4:.4f}", "0.55 0.30 0.18 1", gpos=f"0 0 {-hz * 0.6:.4f}")
        add_geom("geom", "sphere", f"{hx:.4f}", template.rgba, gpos=f"0 0 {hz * 0.25:.4f}")
    elif shape == "sofa":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz:.4f}", template.rgba)
        add_geom("back", "box", f"{hx:.4f} 0.08 {hz * 1.15:.4f}", template.rgba, gpos=f"0 {hy - 0.08:.4f} {hz * 1.1:.4f}")
    elif shape == "bed":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz:.4f}", template.rgba)
        add_geom("headboard", "box", f"{hx:.4f} 0.05 {hz * 1.4:.4f}", "0.45 0.30 0.18 1", gpos=f"0 {hy - 0.05:.4f} {hz * 1.2:.4f}")
    elif shape == "chair":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz * 0.15:.4f}", template.rgba, gpos=f"0 0 {hz * 0.1:.4f}")
        add_geom("back", "box", f"{hx:.4f} 0.03 {hz * 0.55:.4f}", template.rgba, gpos=f"0 {hy - 0.03:.4f} {hz * 0.75:.4f}")
        for lx in (-hx * 0.8, hx * 0.8):
            for ly in (-hy * 0.8, hy * 0.8):
                add_geom(f"leg_{lx:+.1f}_{ly:+.1f}", "cylinder", f"0.02 {hz * 0.5:.4f}", "0.18 0.18 0.20 1", gpos=f"{lx:.4f} {ly:.4f} {-hz * 0.45:.4f}")
    elif shape == "stool":
        seat_z = hz * 0.78
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} 0.025", template.rgba, gpos=f"0 0 {seat_z:.4f}")
        leg_h = hz * 0.88
        for idx_l, (lx, ly) in enumerate(((-hx * 0.78, -hy * 0.78), (hx * 0.78, -hy * 0.78), (-hx * 0.78, hy * 0.78), (hx * 0.78, hy * 0.78))):
            add_geom(f"leg_{idx_l}", "box", f"0.018 0.018 {leg_h:.4f}", "0.15 0.15 0.17 1", gpos=f"{lx:.4f} {ly:.4f} {-hz * 0.10:.4f}")
    elif shape == "table":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} 0.025", template.rgba, gpos=f"0 0 {hz - 0.025:.4f}")
        leg_h = max(0.05, hz - 0.025)
        for idx_l, (lx, ly) in enumerate(((-hx * 0.85, -hy * 0.85), (hx * 0.85, -hy * 0.85), (-hx * 0.85, hy * 0.85), (hx * 0.85, hy * 0.85))):
            add_geom(f"leg_{idx_l}", "box", f"0.025 0.025 {leg_h:.4f}", template.rgba, gpos=f"{lx:.4f} {ly:.4f} {-0.025:.4f}")
    elif shape == "door":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz:.4f}", "0.35 0.22 0.14 1")
        add_geom("frame_l", "box", f"0.03 {hy * 1.4:.4f} {hz:.4f}", "0.20 0.20 0.22 1", gpos=f"{-hx:.4f} 0 0")
        add_geom("frame_r", "box", f"0.03 {hy * 1.4:.4f} {hz:.4f}", "0.20 0.20 0.22 1", gpos=f"{hx:.4f} 0 0")
        add_geom("handle", "sphere", "0.025", "0.82 0.70 0.32 1", gpos=f"{hx * 0.78:.4f} {-hy - 0.02:.4f} -0.05")
    elif shape == "fridge":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz:.4f}", "0.88 0.90 0.92 1")
        add_geom("handle_top", "box", "0.015 0.02 0.18", "0.65 0.68 0.72 1", gpos=f"{-hx * 0.65:.4f} {-hy - 0.015:.4f} {hz * 0.45:.4f}")
        add_geom("handle_bot", "box", "0.015 0.02 0.22", "0.65 0.68 0.72 1", gpos=f"{-hx * 0.65:.4f} {-hy - 0.015:.4f} {-hz * 0.15:.4f}")
    elif shape == "stove":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz:.4f}", "0.78 0.80 0.82 1")
        add_geom("oven_glass", "box", f"{hx * 0.75:.4f} 0.01 {hz * 0.45:.4f}", "0.18 0.20 0.22 1", gpos=f"0 {-hy - 0.005:.4f} {-hz * 0.1:.4f}")
    elif shape == "tv":
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz:.4f}", template.rgba)
        add_geom("stand", "box", f"{hx * 0.35:.4f} 0.08 0.03", "0.20 0.20 0.22 1", gpos=f"0 0 {-hz - 0.03:.4f}")
    elif shape == "lamp":
        add_geom("base", "cylinder", f"{hx:.4f} 0.02", "0.25 0.25 0.28 1", gpos=f"0 0 {-hz + 0.02:.4f}")
        add_geom("pole", "cylinder", f"0.015 {hz * 0.8:.4f}", "0.30 0.30 0.32 1")
        add_geom("geom", "cylinder", f"{hx:.4f} {min(0.14, hz * 0.25):.4f}", template.rgba, gpos=f"0 0 {hz * 0.8:.4f}")
    elif shape == "toilet":
        add_geom("geom", "cylinder", f"{hx:.4f} {hz:.4f}", template.rgba)
        add_geom("tank", "box", f"{hx * 0.9:.4f} 0.08 {hz * 0.9:.4f}", template.rgba, gpos=f"0 {hy - 0.08:.4f} {hz * 1.1:.4f}")
    elif shape == "sphere":
        add_geom("geom", "sphere", f"{hx:.4f}", template.rgba, mass_val=template.mass)
    elif shape == "cylinder":
        add_geom("geom", "cylinder", f"{hx:.4f} {hz:.4f}", template.rgba, mass_val=template.mass)
    else:
        add_geom("geom", "box", f"{hx:.4f} {hy:.4f} {hz:.4f}", template.rgba, mass_val=template.mass)

    return body, geom_names
