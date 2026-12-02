"""Synthetic stand-in environment with the pinned TextCraft call contract."""

import random
import re

from textcraft.crafting_tree import CraftingTree
from textcraft.utils import item_id_to_str


class TextCraft:
    def __init__(self, minecraft_dir):
        self.inventory = {}
        self.crafting_tree = CraftingTree(minecraft_dir=minecraft_dir)
        self.goal = None

    def reset(self, seed=None):
        random.seed(seed)
        self.inventory = {}
        goals = sorted((item for item in self.crafting_tree.recipes if self.crafting_tree.depth(item) >= 2),
                       key=lambda item: (-self.crafting_tree.depth(item), item))
        self.goal = goals[seed % len(goals)]
        lines = []
        for item, recipe in self.crafting_tree.recipes.items():
            inputs = ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in recipe["inputs"].items())
            lines.append(f"craft {recipe['count']} {item_id_to_str(item)} using {inputs}")
        return "Crafting commands:\n" + "\n".join(lines) + f"\n\nGoal: craft {item_id_to_str(self.goal)}.", {}

    def step(self, action):
        reward, terminated = 0, False
        get = re.match(r"get ([0-9]+) (.*)", action)
        craft = re.match(r"craft (?:[0-9]+ )?(.*) using (.*)", action)
        if action == "inventory":
            observation = "Inventory: " + (" ".join(f"[{item_id_to_str(k)}] ({v})" for k, v in self.inventory.items())
                                           or "You are not carrying anything.")
        elif get:
            item = "minecraft:" + get.group(2).strip().replace(" ", "_")
            if self.crafting_tree.is_craftable(item):
                observation = f"Could not find {get.group(2)}"
            else:
                self.inventory[item] = self.inventory.get(item, 0) + int(get.group(1))
                observation = f"Got {get.group(1)} {get.group(2)}"
        elif craft:
            item = "minecraft:" + craft.group(1).strip().replace(" ", "_")
            recipe = self.crafting_tree.recipes.get(item)
            if recipe is None or any(self.inventory.get("minecraft:" + n, 0) < c for n, c in recipe["inputs"].items()):
                observation = f"Could not craft {craft.group(1)}"
            else:
                for name, count in recipe["inputs"].items():
                    self.inventory["minecraft:" + name] -= count
                    if self.inventory["minecraft:" + name] == 0:
                        del self.inventory["minecraft:" + name]
                self.inventory[item] = self.inventory.get(item, 0) + recipe["count"]
                observation = f"Crafted {recipe['count']} {item}"
                if item == self.goal:
                    reward, terminated = 1, True
        else:
            observation = f"Could not execute {action}"
        return observation, reward, terminated, False, {}
