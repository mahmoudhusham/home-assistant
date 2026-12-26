"""Regenerates data/dishes.json, data/recipes.json and data/fridge_classes.json.

The JSON files are the source of truth at runtime; this script just keeps them easy to edit in bulk.
Run: python scripts/build_knowledge.py
"""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def w(name, obj):
    (DATA / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def D(i, n, al, cat, t, modes, rack, q, u, bt, per, pre, done):
    return dict(id=i, name=n, aliases=al, food_category=cat, conventional_temp_c=t, preferred_modes=modes,
                rack_level=rack, base_quantity=q, unit=u, base_time_min=bt, time_per_extra_unit_min=per,
                preheat=pre, doneness=done)


DISHES = [
    D("whole_chicken", "Roast whole chicken", ["roast chicken", "chicken"], "poultry", 200, ["fan", "conventional"], 2, 1.5, "kg", 75, 20, True, "Juices run clear; thickest part of the thigh reads the safe temperature."),
    D("chicken_pieces", "Chicken thighs / drumsticks", ["chicken thighs", "drumsticks", "chicken legs", "chicken wings"], "poultry", 200, ["fan", "conventional", "fan_grill"], 3, 1.0, "kg", 40, 10, True, "Skin golden and crisp; probe the thickest piece near the bone."),
    D("chicken_breast", "Baked chicken breast", ["chicken breast", "chicken fillet"], "poultry", 200, ["fan", "conventional"], 3, 0.5, "kg", 25, 8, True, "No pink in the centre; probe reads the safe temperature."),
    D("roast_beef", "Roast beef (joint)", ["beef roast", "roast beef", "beef joint"], "whole_cut", 190, ["conventional", "fan"], 2, 1.5, "kg", 60, 20, True, "Probe the centre; rest under foil before carving."),
    D("pork_roast", "Roast pork / pork loin", ["pork loin", "pork roast"], "whole_cut", 190, ["conventional", "fan"], 2, 1.5, "kg", 70, 25, True, "Probe the centre; rest before slicing."),
    D("lamb_leg", "Roast leg of lamb", ["lamb", "leg of lamb"], "whole_cut", 190, ["conventional", "fan"], 2, 2.0, "kg", 80, 20, True, "Probe the thickest part away from the bone; rest before carving."),
    D("meatloaf", "Meatloaf", ["meat loaf"], "ground_meat", 180, ["conventional", "fan"], 3, 1.0, "kg", 60, 15, True, "Firm to the touch, juices clear; probe the centre."),
    D("meatballs", "Oven-baked meatballs", ["meatballs", "kofta"], "ground_meat", 200, ["fan", "conventional"], 3, 0.5, "kg", 20, 5, True, "Browned outside; probe one in the middle of the tray."),
    D("salmon_fillet", "Baked salmon fillet", ["salmon", "fish fillet", "baked fish"], "fish", 200, ["fan", "conventional"], 3, 0.5, "kg", 15, 4, True, "Flakes easily with a fork and is opaque in the centre."),
    D("whole_fish", "Whole baked fish", ["sea bass", "sea bream", "whole fish"], "fish", 200, ["conventional", "fan"], 3, 1.0, "kg", 25, 10, True, "Flesh opaque at the bone and flakes easily."),
    D("lasagna", "Lasagna", ["lasagne"], "leftovers", 180, ["conventional", "fan"], 2, 1, "tray", 45, 10, True, "Bubbling edges, golden top; a knife in the centre comes out hot."),
    D("pizza", "Pizza", ["homemade pizza", "frozen pizza"], "none", 230, ["fan_bottom", "conventional", "bottom_only"], 1, 1, "pizza", 12, 3, True, "Base crisp underneath, cheese bubbling and spotted brown."),
    D("bread_loaf", "Bread loaf", ["bread", "loaf"], "none", 220, ["conventional", "fan"], 2, 1, "loaf", 35, 8, True, "Deep golden crust; sounds hollow when tapped underneath."),
    D("cake", "Sponge cake", ["cake", "sponge", "birthday cake"], "none", 180, ["conventional", "fan"], 2, 1, "cake", 30, 8, True, "A skewer in the centre comes out clean; springs back when pressed."),
    D("cookies", "Cookies", ["biscuits", "cookie"], "none", 180, ["fan", "conventional"], 3, 1, "tray", 12, 2, True, "Edges golden, centre still slightly soft."),
    D("muffins", "Muffins / cupcakes", ["muffin", "cupcakes"], "none", 190, ["fan", "conventional"], 3, 12, "pieces", 20, 1, True, "Risen and golden; a skewer comes out clean."),
    D("roast_potatoes", "Roast potatoes", ["potatoes", "oven fries", "wedges"], "none", 220, ["fan", "conventional"], 3, 1.0, "kg", 45, 10, True, "Crisp and golden outside, soft inside when pierced."),
    D("roast_vegetables", "Roast vegetables", ["vegetables", "roasted veggies"], "none", 200, ["fan", "conventional"], 3, 1.0, "kg", 30, 8, True, "Tender with caramelised edges."),
    D("baked_potato", "Jacket / baked potato", ["jacket potato", "baked potatoes"], "none", 200, ["conventional", "fan"], 3, 2, "pieces", 60, 5, True, "A skewer slides in easily."),
    D("quiche", "Quiche", ["tart", "savory tart"], "egg_dish", 180, ["bottom_only", "conventional", "fan_bottom"], 2, 1, "quiche", 35, 8, True, "Filling just set with a slight wobble; probe the centre."),
    D("casserole", "Casserole / gratin", ["gratin", "bake", "moussaka"], "leftovers", 180, ["conventional", "fan"], 2, 1, "dish", 40, 10, True, "Bubbling at the edges and golden on top."),
    D("toast_cheese", "Cheese on toast / melt", ["toast", "cheese toast", "garlic bread"], "none", 220, ["grill", "fan_grill"], 4, 2, "slices", 5, 1, False, "Cheese melted and bubbling; watch closely, it burns fast."),
    D("sausages", "Oven sausages", ["sausage", "hot dogs"], "ground_meat", 200, ["fan_grill", "fan", "conventional"], 3, 0.5, "kg", 22, 5, True, "Browned all over; probe the thickest sausage."),
]


def R(i, n, ing, diet, mins, steps):
    return dict(id=i, name=n, ingredients=ing, diet=diet, time_min=mins, steps=steps)


VEG = ["vegetarian"]
VEGAN = ["vegetarian", "vegan"]
RECIPES = [
    R("omelette", "Cheese & mushroom omelette", ["eggs", "cheese", "mushrooms", "butter"], VEG, 15, "Saute mushrooms in butter, pour in beaten eggs, add cheese, fold."),
    R("spanish_tortilla", "Spanish potato tortilla", ["eggs", "potato", "onion"], VEG, 35, "Slow-fry sliced potato and onion in oil, mix with eggs, cook both sides."),
    R("chicken_stirfry", "Chicken & vegetable stir-fry", ["chicken_breast", "carrot", "green_beans", "onion"], [], 25, "Fry sliced chicken, add vegetables, season and toss until tender."),
    R("roast_chicken_veg", "Tray-roast chicken with potatoes", ["chicken", "potato", "carrot", "onion"], [], 60, "Toss everything in oil and herbs, roast at 200 C until the chicken reaches 74 C inside."),
    R("beef_burgers", "Homemade burgers", ["ground_beef", "onion", "bread", "cheese", "tomato"], [], 25, "Shape seasoned beef with grated onion, cook to 71 C inside, serve in bread with cheese and tomato."),
    R("bolognese", "Quick bolognese", ["ground_beef", "onion", "carrot", "tomato"], [], 40, "Brown beef with onion and carrot, add tomato, simmer 25 min."),
    R("beef_stew", "Beef & vegetable stew", ["beef", "potato", "carrot", "onion"], [], 120, "Brown beef, add vegetables and water, simmer gently until tender."),
    R("garlic_shrimp", "Garlic butter shrimp", ["shrimp", "butter", "lime"], [], 15, "Saute shrimp in garlic butter until opaque, finish with lime juice."),
    R("shrimp_spinach_cream", "Creamy shrimp & spinach", ["shrimp", "spinach", "heavy_cream", "onion"], [], 25, "Cook onion, add shrimp and spinach, stir in cream and reduce."),
    R("creamy_mushroom_chicken", "Creamy mushroom chicken", ["chicken_breast", "mushrooms", "heavy_cream", "onion"], [], 30, "Sear chicken, cook mushrooms and onion, add cream and simmer."),
    R("ham_cheese_toastie", "Ham & cheese toastie", ["bread", "ham", "cheese", "butter"], [], 10, "Butter bread, fill with ham and cheese, toast in a pan."),
    R("spinach_goat_cheese_salad", "Spinach, goat cheese & strawberry salad", ["spinach", "goat_cheese", "strawberries"], VEG, 10, "Toss spinach and sliced strawberries, crumble goat cheese, dress with oil and vinegar."),
    R("sweet_potato_mash", "Sweet potato & carrot mash", ["sweet_potato", "carrot", "butter"], VEG, 30, "Boil, drain and mash with butter and seasoning."),
    R("veg_soup", "Vegetable soup", ["potato", "carrot", "onion", "tomato"], VEGAN, 40, "Sweat onion, add chopped vegetables and water, simmer and blend."),
    R("corn_fritters", "Corn fritters", ["corn", "eggs", "flour", "cheese"], VEG, 25, "Mix corn, egg, flour and cheese, fry spoonfuls until golden."),
    R("banana_pancakes", "Banana pancakes", ["banana", "eggs", "flour", "milk"], VEG, 20, "Whisk mashed banana with eggs, flour and milk, fry small pancakes."),
    R("berry_smoothie", "Berry smoothie", ["blueberries", "strawberries", "banana", "milk"], VEG, 5, "Blend everything until smooth."),
    R("chocolate_mug_cake", "Chocolate mug cake", ["chocolate", "flour", "eggs", "milk", "butter"], VEG, 5, "Mix in a mug, microwave about 90 seconds."),
    R("apple_crumble", "Apple crumble", ["apple", "flour", "butter"], VEG, 45, "Slice apples into a dish, rub flour, butter and sugar into a crumble, bake at 180 C."),
    R("green_bean_tomato", "Green beans in tomato", ["green_beans", "tomato", "onion"], VEGAN, 25, "Soften onion in oil, add tomato and beans, simmer until tender."),
    R("mushroom_spinach_saute", "Garlic mushrooms & spinach", ["mushrooms", "spinach"], VEGAN, 10, "Saute mushrooms with garlic in oil, wilt in spinach."),
    R("baked_potato_cheese", "Baked potatoes with cheese", ["potato", "cheese", "butter"], VEG, 65, "Bake potatoes at 200 C, split and fill with butter and cheese."),
    R("chicken_lime_salad", "Lime chicken salad", ["chicken_breast", "spinach", "tomato", "lime"], [], 20, "Cook chicken to 74 C, slice over spinach and tomato, dress with lime and oil."),
    R("french_toast", "French toast", ["bread", "eggs", "milk", "butter"], VEG, 15, "Dip bread in egg and milk, fry in butter."),
]

FRIDGE_CLASSES = ["apple", "banana", "beef", "blueberries", "bread", "butter", "carrot", "cheese", "chicken",
                  "chicken_breast", "chocolate", "corn", "eggs", "flour", "goat_cheese", "green_beans", "ground_beef",
                  "ham", "heavy_cream", "lime", "milk", "mushrooms", "onion", "potato", "shrimp", "spinach",
                  "strawberries", "sugar", "sweet_potato", "tomato"]

if __name__ == "__main__":
    w("dishes.json", {"dishes": DISHES})
    w("recipes.json", {"recipes": RECIPES})
    w("fridge_classes.json", {"classes": FRIDGE_CLASSES})
    print(f"{len(DISHES)} dishes, {len(RECIPES)} recipes, {len(FRIDGE_CLASSES)} fridge classes")
