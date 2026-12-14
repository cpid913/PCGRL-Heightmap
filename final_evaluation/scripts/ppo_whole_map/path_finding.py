import heapq

'''
The player can only climb one block high or jump one block below
'''
def can_move(heightmap, a, b) -> bool:
    return abs(heightmap[b[0]][b[1]] - heightmap[a[0]][a[1]]) <= 1

'''
Return a list of reachable neighbors from the current cell
'''
def get_neighbors(heightmap, cell):
    neighbors = []
    rows, cols = len(heightmap), len(heightmap[0])
    r, c = cell
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and can_move(heightmap, cell, (nr, nc)):
            neighbors.append((nr, nc))
    return neighbors

'''
Manhattan distance as the heuristic function
'''
def heuristic(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

'''
A*
'''
def Astar(heightmap, start, goal):
    # The search heap that pops the cell with the smallest heuristic score
    search_heap = [(heuristic(start, goal), 0, start)]

    # For constructing the path
    came_from = {}

    # This dictionary stores the path length between each cell and the start point
    g_dict = {start: 0}

    visited = set()

    while search_heap:
        _, g, current = heapq.heappop(search_heap)
        # Skip visited cell
        if current in visited:
            continue
        # Return the path if goal is reached
        if current == goal:
            visited.add(current)
            return reconstruct(came_from, current), visited

        visited.add(current)

        for nb in get_neighbors(heightmap, current):
            # Skip visited cell
            if nb in visited:
                continue
            next_g = g + 1  # uniform step cost
            if next_g < g_dict.get(nb, float("inf")):
                g_dict[nb] = next_g
                came_from[nb] = current
                f = next_g + heuristic(nb, goal)
                heapq.heappush(search_heap, (f, next_g, nb))

    return None, None

'''
Get the path
'''
def reconstruct(came_from, current):
    if current not in came_from:
        return [current]
    return reconstruct(came_from, came_from[current]) + [current]

'''
Floodfill that tries to cover the whole map
'''
def floodfill(heightmap, start):
    # The search heap that pops the cell with the smallest heuristic score
    current_step = {start}
    visited = set()

    # Loop until the stopping criteria is met
    while current_step:
        new_step = set()
        for current in current_step:
            # Skip visited cell
            if current in visited:
                continue

            visited.add(current)

            for nb in get_neighbors(heightmap, current):
                # Skip visited cell
                if nb in visited:
                    continue
                new_step.add(nb)

        current_step = new_step

    return visited

# '''
# Floodfill that stops when reaches the main quest (maybe try a different stopping condition?)
# '''
# def floodfill_stop(heightmap, start, goal):
#     # The search heap that pops the cell with the smallest heuristic score
#     current_step = {start}
#     stop = False
#     visited = set()
#     step_count = 0
#
#     # Loop until the stopping criteria is met
#     while not stop and current_step:
#         new_step = set()
#         for current in current_step:
#             # Skip visited cell
#             if current in visited:
#                 continue
#             # Stop the loop if the goal is reached
#             if current == goal:
#                 visited.add(current)
#                 stop = True
#
#             visited.add(current)
#
#             for nb in get_neighbors(heightmap, current):
#                 # Skip visited cell
#                 if nb in visited:
#                     continue
#                 new_step.add(nb)
#
#         current_step = new_step
#         step_count += 1
#
#     return visited

'''
Floodfill that stops when reaches the main quest (faster version of the one above, same output).
Returns every cell whose step distance from start is <= the goal's distance,
or the whole reachable region if the goal is unreachable.
Speedups: reads heights from a flat Python list instead of indexing numpy per cell,
uses flat int indices (r * cols + c) instead of tuples, inlines the neighbor checks,
and marks cells as seen when they are queued so each cell is processed once.
'''
def floodfill_stop(heightmap, start, goal):
    # Flatten the heightmap into a plain Python list (works for numpy arrays and nested lists)
    h = heightmap.ravel().tolist() if hasattr(heightmap, "ravel") else [v for row in heightmap for v in row]
    rows, cols = len(heightmap), len(heightmap[0])
    n = rows * cols
    s = start[0] * cols + start[1]
    g = goal[0] * cols + goal[1]

    seen = bytearray(n)
    seen[s] = 1
    frontier = [s]
    out = [s]
    found = s == g

    # Expand one BFS layer at a time; stop after the layer that contains the goal
    while frontier and not found:
        nxt = []
        for i in frontier:
            hi = h[i]
            c = i % cols
            # Up
            if i >= cols:
                j = i - cols
                if not seen[j] and -1 <= h[j] - hi <= 1:
                    seen[j] = 1
                    nxt.append(j)
            # Down
            if i < n - cols:
                j = i + cols
                if not seen[j] and -1 <= h[j] - hi <= 1:
                    seen[j] = 1
                    nxt.append(j)
            # Left
            if c:
                j = i - 1
                if not seen[j] and -1 <= h[j] - hi <= 1:
                    seen[j] = 1
                    nxt.append(j)
            # Right
            if c != cols - 1:
                j = i + 1
                if not seen[j] and -1 <= h[j] - hi <= 1:
                    seen[j] = 1
                    nxt.append(j)
        out.extend(nxt)
        found = seen[g]
        frontier = nxt

    return {(i // cols, i % cols) for i in out}

'''
Floodfill but with heuristic
'''
def floodfill_heuristic(heightmap, start, goal, shortest_len):
    # The search heap that pops the cell with the smallest heuristic score
    search_heap = [(heuristic(start, goal), 0, start)]

    # This dictionary stores the path length between each cell and the start point
    g_dict = {start: 0}

    visited = set()

    while search_heap:
        _, g, current = heapq.heappop(search_heap)
        # Skip visited cell
        if current in visited:
            continue

        visited.add(current)

        for nb in get_neighbors(heightmap, current):
            # Skip visited cell
            if nb in visited:
                continue
            next_g = g + 1
            if next_g < g_dict.get(nb, float("inf")):
                g_dict[nb] = next_g
                f = next_g + heuristic(nb, goal)
                if f < shortest_len + 2:
                    heapq.heappush(search_heap, (f, next_g, nb))

    return visited
'''
Dijkstra for the cheapest way to make the main quest reachable.
Stepping from cell c to a 4-neighbor a costs max(0, |h_a - h_c| - 1), i.e. how many height units
exceed the one-block climb/drop limit. Every cell in floodfill_area (plus spawn) is a source with
cost 0, so if goal is already in the area the result is 0.
Returns the minimum total cost from the spawn/floodfill area to goal (always finite on a grid).
'''
def dijkstra_cost(heightmap, spawn, goal, floodfill_area):
    h = heightmap.ravel().tolist() if hasattr(heightmap, "ravel") else [v for row in heightmap for v in row]
    rows, cols = len(heightmap), len(heightmap[0])
    n = rows * cols
    g = goal[0] * cols + goal[1]

    INF = float("inf")
    dist = [INF] * n
    heap = []
    for r, c in set(floodfill_area) | {tuple(spawn)}:
        i = r * cols + c
        dist[i] = 0
        heap.append((0, i))
    if dist[g] == 0:
        return 0
    heapq.heapify(heap)

    done = bytearray(n)
    while heap:
        d, i = heapq.heappop(heap)
        if done[i]:
            continue
        if i == g:
            return d
        done[i] = 1
        hi = h[i]
        c = i % cols
        for j, ok in ((i - cols, i >= cols), (i + cols, i < n - cols), (i - 1, c != 0), (i + 1, c != cols - 1)):
            if ok and not done[j]:
                nd = d + max(0, abs(h[j] - hi) - 1)
                if nd < dist[j]:
                    dist[j] = nd
                    heapq.heappush(heap, (nd, j))
    return dist[g]
