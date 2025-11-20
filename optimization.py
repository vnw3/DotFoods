import pandas as pd
from math import floor, ceil

# Physical Constants (in inches)
TRUCK_HEIGHT_INCHES = 103.5
TRUCK_LENGTH_INCHES = 618.0  # 51.5 ft
TRUCK_WIDTH_INCHES = 100.5   # 8.35 ft
PALLET_HEIGHT_INCHES = 6.0
PALLET_LENGTH_INCHES = 48.0
PALLET_WIDTH_INCHES = 40.0

# Normalized Constants (normalized to truck height)
TRUCK_MAX_HEIGHT = 1.0  # Represents 103.5 inches
PALLET_THICKNESS = PALLET_HEIGHT_INCHES / TRUCK_HEIGHT_INCHES  # 6/103.5 = 0.05797
AVAILABLE_STACKING_HEIGHT = (TRUCK_HEIGHT_INCHES - PALLET_HEIGHT_INCHES) / TRUCK_HEIGHT_INCHES  # 97.5/103.5 = 0.94203

# Floor capacity calculation
FLOOR_POSITIONS_LENGTH = int(TRUCK_LENGTH_INCHES / PALLET_LENGTH_INCHES)  # 12
FLOOR_POSITIONS_WIDTH = int(TRUCK_WIDTH_INCHES / PALLET_WIDTH_INCHES)     # 2
TOTAL_FLOOR_POSITIONS = FLOOR_POSITIONS_LENGTH * FLOOR_POSITIONS_WIDTH    # 24

EPS = 1e-9


def best_fit_decreasing_pack(sizes, capacity, items):
    """
    Packs items into bins using Best Fit Decreasing algorithm.
    
    Args:
        sizes: List of item sizes (volumes/heights) to pack
        capacity: Maximum capacity per bin
        items: List of item identifiers corresponding to sizes
        
    Returns:
        List of bins, where each bin is a list of (original_index, size, item) tuples
    """
    # Sort items by size (largest first) with original indices
    indexed = sorted(enumerate(zip(sizes, items)), key=lambda x: -x[1][0])
    bins = []  # List of bins, each bin is a list of (index, size, item) tuples
    rem = []   # Remaining capacity for each bin
    
    for idx, (sz, item) in indexed:
        # Find the bin with minimum remaining space that can fit this item
        best_bin_idx = -1
        min_remaining = float('inf')
        
        for i, r in enumerate(rem):
            if sz <= r + EPS and r < min_remaining:
                best_bin_idx = i
                min_remaining = r
        
        if best_bin_idx != -1:
            # Place in best fitting bin
            bins[best_bin_idx].append((idx, sz, item))
            rem[best_bin_idx] -= sz
        else:
            # Create new bin
            bins.append([(idx, sz, item)])
            rem.append(capacity - sz)
    
    return bins


def calculate_layer_height(item_hi, normalize=True):
    """
    Calculate the height of one layer for an item.
    
    Args:
        item_hi: Number of layers that fit on a pallet for this item
        normalize: If True, return normalized height; if False, return inches
        
    Returns: Height of one layer (normalized or in inches)
    """
    # Available stacking height on one pallet (excluding pallet itself)
    available_height_inches = TRUCK_HEIGHT_INCHES - PALLET_HEIGHT_INCHES  # 97.5"
    
    # Height of one layer in inches
    layer_height_inches = available_height_inches / item_hi
    
    if normalize:
        # Normalize to truck height
        return layer_height_inches / TRUCK_HEIGHT_INCHES
    else:
        return layer_height_inches


def pallet_optimization(df):
    rows = []
    df = df.copy()
    
    # Ensure correct data types
    df["Customer Quantity Received"] = df["Customer Quantity Received"].astype(float)
    df["Item Ti"] = df["Item Ti"].astype(float)
    df["Item Hi"] = df["Item Hi"].astype(float)
    df["Item_Vol_i"] = df["Item_Vol_i"].astype(float)
    
    for (cust, load), g in df.groupby(["Customer #", "Customer Load Number"]):
        full_pallets = 0
        rounded_up_full_pallets = 0
        junk_items = []  # List to store junk items: item, cases_for_junk, vol_per_case, item_ti, item_hi
        
        # PHASE 1: Identify full pallets and junk items
        for _, r in g.iterrows():
            item = r["Item DOT Number"]
            qty = float(r["Customer Quantity Received"])
            item_ti = float(r["Item Ti"])   # cases per layer
            item_hi = float(r["Item Hi"])   # layers per pallet
            vol_per_case = float(r["Item_Vol_i"])
            
            # Validation
            if item_ti <= EPS or item_hi <= EPS:
                print(f"Warning: Invalid Ti/Hi for item {item} (Ti={item_ti}, Hi={item_hi}). Skipping.")
                continue
            
            if qty <= EPS:
                continue  # Skip items with zero or negative quantity
            
            # Calculate how many layers we have
            layers = qty / item_ti
            
            if layers >= item_hi - EPS:
                # We have at least one full pallet
                full_pallet_count = int(layers / item_hi)
                full_pallets += full_pallet_count
                
                # Calculate remainder
                remainder_layers = layers - (full_pallet_count * item_hi)
                remainder_cases = remainder_layers * item_ti
                
                if remainder_cases > EPS:
                    junk_items.append({
                        "item": item,
                        "cases_for_junk": remainder_cases,
                        "vol_per_case": vol_per_case,
                        "item_ti": item_ti,
                        "item_hi": item_hi
                    })
            else:
                # Less than one full pallet
                fill_ratio = layers / item_hi
                
                if fill_ratio >= 0.75 - EPS:
                    # Round up to full pallet (75% rule)
                    # Note: The remaining 25% space is left empty per business rule
                    rounded_up_full_pallets += 1
                else:
                    # Goes to junk
                    junk_items.append({
                        "item": item,
                        "cases_for_junk": qty,
                        "vol_per_case": vol_per_case,
                        "item_ti": item_ti,
                        "item_hi": item_hi
                    })
        
        # PHASE 2: Allocate same-SKU layers into vertical stacks
        stacks = []  # Each stack represents one floor position
        
        # Sort junk items by number of cases (largest first)
        junk_items.sort(key=lambda x: x["cases_for_junk"], reverse=True)
        
        partials = []  # (item, partial_volume) for items that can't form full layers
        
        for ji in junk_items:
            item = ji["item"]
            cases = ji["cases_for_junk"]
            item_ti = ji["item_ti"]
            item_hi = ji["item_hi"]
            vol_per_case = ji["vol_per_case"]
            
            # Calculate layer height for this SKU (normalized)
            layer_height = calculate_layer_height(item_hi, normalize=True)
            
            # How many full layers can we make?
            full_layers = int(cases / item_ti)
            remaining_cases = cases - (full_layers * item_ti)
            
            # Place each full layer of this SKU
            for _ in range(full_layers):
                placed = False
                
                # RULE 1: Try to place on stacks where top is same SKU (no pallet break needed)
                for s in stacks:
                    top_item = s["top_item"]
                    if top_item == item:
                        # Same SKU on same SKU - no pallet break needed
                        if s["height"] + layer_height <= TRUCK_MAX_HEIGHT + EPS:
                            s["items"].append((item, layer_height))
                            s["height"] += layer_height
                            placed = True
                            break
                
                if placed:
                    continue
                
                # RULE 2: Try to place on stacks with different SKU (requires pallet break)
                for s in stacks:
                    top_item = s["top_item"]
                    if top_item != "MIXED":  # Don't place pure SKU layers on mixed
                        required = PALLET_THICKNESS + layer_height
                        if s["height"] + required <= TRUCK_MAX_HEIGHT + EPS:
                            s["items"].append(("__PALLET_BREAK__", PALLET_THICKNESS))
                            s["height"] += PALLET_THICKNESS
                            s["breaks"] += 1
                            s["items"].append((item, layer_height))
                            s["height"] += layer_height
                            s["top_item"] = item
                            placed = True
                            break
                
                if placed:
                    continue
                
                # RULE 3: Start new floor position (base pallet + layer)
                new_height = PALLET_THICKNESS + layer_height
                if new_height <= TRUCK_MAX_HEIGHT + EPS:
                    new_stack = {
                        "height": new_height,
                        "items": [("__BASE__", PALLET_THICKNESS), (item, layer_height)],
                        "breaks": 0,
                        "top_item": item,
                        "mixed_items": set()
                    }
                    stacks.append(new_stack)
                else:
                    print(f"Warning: Single layer of item {item} (height={new_height:.4f}) exceeds truck max height. Skipping.")
        
            # Handle leftover partial cases (can't form a full layer)
            if remaining_cases > EPS:
                partial_vol = remaining_cases * vol_per_case
                partials.append((item, partial_vol))
        
        # PHASE 3: Create mixed layers from partials using Best Fit Decreasing
        if partials:
            partial_items = [item for (item, _) in partials]
            partial_vols = [pv for (_, pv) in partials]
            
            # Calculate maximum capacity for mixed layers
            # We use the available stacking height as capacity
            # This represents the maximum "volume" a mixed layer can occupy
            mixed_layer_max_capacity = AVAILABLE_STACKING_HEIGHT
            
            # Pack partials into bins using Best Fit Decreasing
            bins = best_fit_decreasing_pack(partial_vols, capacity=mixed_layer_max_capacity, items=partial_items)
            
            for b in bins:
                # Calculate total volume (height) of this mixed bin
                bin_total = sum(sz for (_, sz, _) in b)
                # Get unique items in this bin
                unique_items_in_bin = set(item for (_, _, item) in b)
                placed = False
                
                # RULE 1: Try to place on stacks where top is already MIXED (no pallet break)
                for s in stacks:
                    top_item = s["top_item"]
                    
                    if top_item == "MIXED":
                        # Mixed on mixed - no pallet break needed
                        if s["height"] + bin_total <= TRUCK_MAX_HEIGHT + EPS:
                            s["items"].append(("MIXED", bin_total))
                            s["height"] += bin_total
                            s["mixed_items"].update(unique_items_in_bin)
                            placed = True
                            break
                
                if placed:
                    continue
                
                # RULE 2: Try to place on stacks with pure SKU top (requires pallet break)
                for s in stacks:
                    top_item = s["top_item"]
                    
                    if top_item != "MIXED":
                        # Mixed on pure SKU - pallet break needed
                        required = PALLET_THICKNESS + bin_total
                        if s["height"] + required <= TRUCK_MAX_HEIGHT + EPS:
                            s["items"].append(("__PALLET_BREAK__", PALLET_THICKNESS))
                            s["height"] += PALLET_THICKNESS
                            s["breaks"] += 1
                            s["items"].append(("MIXED", bin_total))
                            s["height"] += bin_total
                            s["top_item"] = "MIXED"
                            s["mixed_items"].update(unique_items_in_bin)
                            placed = True
                            break
                
                if placed:
                    continue
                
                # RULE 3: Start new floor position with mixed layer
                new_height = PALLET_THICKNESS + bin_total
                if new_height <= TRUCK_MAX_HEIGHT + EPS:
                    new_stack = {
                        "height": new_height,
                        "items": [("__BASE__", PALLET_THICKNESS), ("MIXED", bin_total)],
                        "breaks": 0,
                        "top_item": "MIXED",
                        "mixed_items": unique_items_in_bin.copy()
                    }
                    stacks.append(new_stack)
                else:
                    print(f"Warning: Mixed layer (height={new_height:.4f}) exceeds truck max height. Skipping.")
        
        # PHASE 4: Calculate final metrics and identify mixed pallets
        junk_base_pallets = len(stacks)
        pallet_breaks_between_layers = sum(s["breaks"] for s in stacks)
        
        base_pallets_full = full_pallets + rounded_up_full_pallets
        base_pallets_junk = junk_base_pallets
        total_base_pallets = base_pallets_full + base_pallets_junk
        total_pallets_used = base_pallets_full + base_pallets_junk + pallet_breaks_between_layers
        
        # Count pallets (floor pallets or pallet breaks) that have MIXED layers directly on top
        total_mixed_pallets = 0
        mixed_pallets_item_counts = []
        
        for s in stacks:
            # Check each item in the stack to see if it's a pallet with MIXED on top
            for i in range(len(s["items"]) - 1):
                current_item = s["items"][i]
                next_item = s["items"][i + 1]
                
                # Check if current item is a pallet (base or break) and next item is MIXED
                if (current_item[0] == "__BASE__" or current_item[0] == "__PALLET_BREAK__") and next_item[0] == "MIXED":
                    total_mixed_pallets += 1
                    # Store the count of unique items in this mixed layer
                    if len(s["mixed_items"]) > 0:
                        mixed_pallets_item_counts.append(len(s["mixed_items"]))
        
        # Build the result row
        result_row = {
            "Customer #": cust,
            "Customer Load Number": load,
            "Base Pallets (Fully Utilized)": int(base_pallets_full),
            "Base Pallets (Junk Side)": int(base_pallets_junk),
            "Total Base Pallets": int(total_base_pallets),
            "Pallet Breaks (Between Layers)": int(pallet_breaks_between_layers),
            "Total Mixed Pallets": int(total_mixed_pallets),
            "Total Pallets Used": int(total_pallets_used)
        }
        
        # Add dynamic columns for each mixed pallet
        for i, item_count in enumerate(mixed_pallets_item_counts, start=1):
            result_row[f"Mixed Pallet #{i} Item Count"] = int(item_count)
        
        rows.append(result_row)
    
    return pd.DataFrame(rows)


# Main
if __name__ == "__main__":
    file_path = "Normalized data.csv"
    df = pd.read_csv(file_path)
    result = pallet_optimization(df)
    print(result)
    result.to_csv("Pallet_Optimization_Result.csv", index=False)