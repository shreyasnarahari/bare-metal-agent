"""Synthetic stand-in recipe loader: reads <minecraft_dir>/recipes/*.json through os.listdir (like the pinned module)."""

import json
import os


class CraftingTree:
    def __init__(self, minecraft_dir):
        self.recipes = {}
        for name in os.listdir(os.path.join(minecraft_dir, "recipes")):
            with open(os.path.join(minecraft_dir, "recipes", name), encoding="utf-8") as handle:
                recipe = json.load(handle)
            self.recipes["minecraft:" + recipe["output"]] = recipe

    def is_craftable(self, item_id):
        return item_id in self.recipes

    def depth(self, item_id):
        recipe = self.recipes.get(item_id)
        if recipe is None:
            return 0
        return 1 + max(self.depth("minecraft:" + name) for name in recipe["inputs"])
