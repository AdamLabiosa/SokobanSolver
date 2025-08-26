import sys
import collections
import numpy as np
import heapq
import time


class PriorityQueue:
    """Define a PriorityQueue data structure that will be used"""

    def __init__(self):
        self.Heap = []
        self.Count = 0

    def push(self, item, priority):
        entry = (priority, self.Count, item)
        heapq.heappush(self.Heap, entry)
        self.Count += 1

    def pop(self):
        (_, _, item) = heapq.heappop(self.Heap)
        return item

    def isEmpty(self):
        return len(self.Heap) == 0


"""Load puzzles and define the rules of sokoban"""


def transferToGameState(layout):
    """Transfer the layout of initial puzzle.
    Supports both original sokoban chars and Boxoban chars:
      original: ' ', '#', '&', 'B', '.', 'X'
      boxoban: ' ', '#', '@', '+', '$', '*', '.'
    Internally uses:
      0 free, 1 wall, 2 player, 3 box, 4 goal, 5 box on goal, 6 player on goal
    """
    layout = [x.replace("\n", "") for x in layout]
    layout = [",".join(layout[i]) for i in range(len(layout))]
    layout = [x.split(",") for x in layout]
    maxColsNum = max([len(x) for x in layout])
    for irow in range(len(layout)):
        for icol in range(len(layout[irow])):
            ch = layout[irow][icol]
            # Boxoban and common sokoban symbols
            if ch == " ":
                layout[irow][icol] = 0  # free space
            elif ch == "#":
                layout[irow][icol] = 1  # wall
            # player
            elif ch in ("&", "@"):
                layout[irow][icol] = 2  # player
            elif ch == "+":
                layout[irow][icol] = 6  # player on goal
            # box
            elif ch in ("B", "$"):
                layout[irow][icol] = 3  # box
            elif ch == "*":
                layout[irow][icol] = 5  # box on goal
            # goal
            elif ch in (".",):
                layout[irow][icol] = 4  # goal
            elif ch == "X":
                layout[irow][icol] = 5  # box on goal (legacy)
            else:
                # unknown character -> treat as free for safety
                layout[irow][icol] = 0
        colsNum = len(layout[irow])
        if colsNum < maxColsNum:
            layout[irow].extend([1 for _ in range(maxColsNum - colsNum)])
    return np.array(layout)


def PosOfPlayer(gameState):
    """Return the position of agent (handles player-on-goal code 6)."""
    pos = np.argwhere((gameState == 2) | (gameState == 6))
    return tuple(pos[0])  # e.g. (2, 2)


def PosOfBoxes(gameState):
    """Return the positions of boxes"""
    return tuple(
        tuple(x) for x in np.argwhere((gameState == 3) | (gameState == 5))
    )  # e.g. ((2, 3), (3, 4), (4, 4), (6, 1), (6, 4), (6, 5))


def PosOfWalls(gameState):
    """Return the positions of walls"""
    return tuple(tuple(x) for x in np.argwhere(gameState == 1))  # e.g. like those above


def PosOfGoals(gameState):
    """Return the positions of goals (handles player-on-goal code 6 and box-on-goal code 5)."""
    return tuple(
        tuple(x)
        for x in np.argwhere((gameState == 4) | (gameState == 5) | (gameState == 6))
    )  # e.g. like those above


def isEndState(posBox):
    """Check if all boxes are on the goals (i.e. pass the game)"""
    return sorted(posBox) == sorted(posGoals)


def isLegalAction(action, posPlayer, posBox):
    """Check if the given action is legal"""
    xPlayer, yPlayer = posPlayer
    if action[-1].isupper():  # the move was a push
        x1, y1 = xPlayer + 2 * action[0], yPlayer + 2 * action[1]
    else:
        x1, y1 = xPlayer + action[0], yPlayer + action[1]
    return (x1, y1) not in posBox + posWalls


def legalActions(posPlayer, posBox):
    """Return all legal actions for the agent in the current game state"""
    allActions = [
        [-1, 0, "u", "U"],
        [1, 0, "d", "D"],
        [0, -1, "l", "L"],
        [0, 1, "r", "R"],
    ]
    xPlayer, yPlayer = posPlayer
    legalActions = []
    for action in allActions:
        x1, y1 = xPlayer + action[0], yPlayer + action[1]
        if (x1, y1) in posBox:  # the move was a push
            action.pop(2)  # drop the little letter
        else:
            action.pop(3)  # drop the upper letter
        if isLegalAction(action, posPlayer, posBox):
            legalActions.append(action)
        else:
            continue
    return tuple(tuple(x) for x in legalActions)  # e.g. ((0, -1, 'l'), (0, 1, 'R'))


def updateState(posPlayer, posBox, action):
    """Return updated game state after an action is taken"""
    xPlayer, yPlayer = posPlayer  # the previous position of player
    newPosPlayer = [
        xPlayer + action[0],
        yPlayer + action[1],
    ]  # the current position of player
    posBox = [list(x) for x in posBox]
    if action[-1].isupper():  # if pushing, update the position of box
        posBox.remove(newPosPlayer)
        posBox.append([xPlayer + 2 * action[0], yPlayer + 2 * action[1]])
    posBox = tuple(tuple(x) for x in posBox)
    newPosPlayer = tuple(newPosPlayer)
    return newPosPlayer, posBox


def isFailed(posBox):
    """This function used to observe if the state is potentially failed, then prune the search"""
    rotatePattern = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [2, 5, 8, 1, 4, 7, 0, 3, 6],
        [0, 1, 2, 3, 4, 5, 6, 7, 8][::-1],
        [2, 5, 8, 1, 4, 7, 0, 3, 6][::-1],
    ]
    flipPattern = [
        [2, 1, 0, 5, 4, 3, 8, 7, 6],
        [0, 3, 6, 1, 4, 7, 2, 5, 8],
        [2, 1, 0, 5, 4, 3, 8, 7, 6][::-1],
        [0, 3, 6, 1, 4, 7, 2, 5, 8][::-1],
    ]
    allPattern = rotatePattern + flipPattern

    for box in posBox:
        if box not in posGoals:
            board = [
                (box[0] - 1, box[1] - 1),
                (box[0] - 1, box[1]),
                (box[0] - 1, box[1] + 1),
                (box[0], box[1] - 1),
                (box[0], box[1]),
                (box[0], box[1] + 1),
                (box[0] + 1, box[1] - 1),
                (box[0] + 1, box[1]),
                (box[0] + 1, box[1] + 1),
            ]
            for pattern in allPattern:
                newBoard = [board[i] for i in pattern]
                if newBoard[1] in posWalls and newBoard[5] in posWalls:
                    return True
                elif (
                    newBoard[1] in posBox
                    and newBoard[2] in posWalls
                    and newBoard[5] in posWalls
                ):
                    return True
                elif (
                    newBoard[1] in posBox
                    and newBoard[2] in posWalls
                    and newBoard[5] in posBox
                ):
                    return True
                elif (
                    newBoard[1] in posBox
                    and newBoard[2] in posBox
                    and newBoard[5] in posBox
                ):
                    return True
                elif (
                    newBoard[1] in posBox
                    and newBoard[6] in posBox
                    and newBoard[2] in posWalls
                    and newBoard[3] in posWalls
                    and newBoard[8] in posWalls
                ):
                    return True
    return False


def heuristic(posPlayer, posBox):
    """A heuristic function to calculate the overall distance between the else boxes and the else goals"""
    distance = 0
    completes = set(posGoals) & set(posBox)
    sortposBox = list(set(posBox).difference(completes))
    sortposGoals = list(set(posGoals).difference(completes))
    for i in range(len(sortposBox)):
        distance += (abs(sortposBox[i][0] - sortposGoals[i][0])) + (
            abs(sortposBox[i][1] - sortposGoals[i][1])
        )
    return distance


def cost(actions):
    """A cost function"""
    return len([x for x in actions if x.islower()])


def _reachable_positions(player_pos, boxes):
    """Return set of positions player can reach without moving boxes."""
    h, w = gameState.shape
    blocked = set(boxes) | set(posWalls)
    frontier = collections.deque([player_pos])
    reached = {player_pos}
    while frontier:
        x, y = frontier.popleft()
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if (nx, ny) in blocked or (nx, ny) in reached:
                continue
            # inside bounds
            if 0 <= nx < h and 0 <= ny < w:
                reached.add((nx, ny))
                frontier.append((nx, ny))
    return reached


def _is_corner_deadlock(boxes):
    """Conservative corner deadlock detector:
    - If a box (not on a goal) has walls on two orthogonal sides (e.g. up+left)
      then it cannot be moved to any goal => deadlock.
    This version only treats actual walls as blockers (not other boxes),
    which avoids many false positives.
    """
    walls = set(posWalls)
    goals = set(posGoals)
    for bx, by in boxes:
        if (bx, by) in goals:
            continue
        # check simple corner: up+left, up+right, down+left, down+right
        up = (bx - 1, by)
        down = (bx + 1, by)
        left = (bx, by - 1)
        right = (bx, by + 1)

        # If either adjacent square is a goal we allow the configuration (conservative)
        # because being next to a goal may make the box solvable.
        if up in goals or down in goals or left in goals or right in goals:
            continue

        if up in walls and left in walls:
            return True
        if up in walls and right in walls:
            return True
        if down in walls and left in walls:
            return True
        if down in walls and right in walls:
            return True
    return False


def _heuristic_push(boxes):
    """Admissible heuristic for push-based search:
    sum over boxes of Manhattan distance to the nearest goal (allow duplicates).
    It's simple, fast and admissible.
    """
    goals = posGoals
    hval = 0
    for bx, by in boxes:
        if (bx, by) in goals:
            continue
        # distance to the nearest goal
        d = min(abs(bx - gx) + abs(by - gy) for gx, gy in goals)
        hval += d
    return hval


def aStarSearch():
    """Push-based A* search.
    - State: (boxes_tuple, player_pos)
    - Expand pushes only: for each box and direction, if player can reach the square behind the box, push.
    - Cost: 1 per push (so heuristic measuring box-to-goal manhattan is admissible).
    """
    beginBox = PosOfBoxes(gameState)
    beginPlayer = PosOfPlayer(gameState)
    start_boxes = tuple(sorted(beginBox))
    start_player = beginPlayer

    # frontier: heap of (f, counter, (boxes_tuple, player_pos, g, actions_list))
    heap = []
    counter = 0

    start_h = _heuristic_push(start_boxes)
    heapq.heappush(heap, (start_h, counter, (start_boxes, start_player, 0, [])))
    counter += 1

    # closed with best g found for (boxes, player)
    best_g = dict()
    best_g[(start_boxes, start_player)] = 0

    while heap:
        f, _, (boxes, player, g, actions) = heapq.heappop(heap)

        # goal test
        if sorted(boxes) == sorted(posGoals):
            # actions are push directions using 'UDLR' uppercase to indicate pushes; convert to letters
            print("".join(actions).replace(",", ""))
            return

        # compute reachable positions for player for current boxes
        reachable = _reachable_positions(player, boxes)

        boxes_set = set(boxes)
        h_w, w_w = gameState.shape

        # for each box, try 4 push directions
        for i, (bx, by) in enumerate(boxes):
            for dx, dy, move_char in [
                (-1, 0, "U"),
                (1, 0, "D"),
                (0, -1, "L"),
                (0, 1, "R"),
            ]:
                behind = (bx - dx, by - dy)  # where player must stand to push
                target = (bx + dx, by + dy)  # where box would move
                # inside bounds check
                if not (0 <= target[0] < h_w and 0 <= target[1] < w_w):
                    continue
                # target must be free (not wall, not another box)
                if target in posWalls or target in boxes_set:
                    continue
                # player must be able to reach the 'behind' square
                if behind not in reachable:
                    continue
                # apply push
                new_boxes = list(boxes)
                new_boxes[i] = target
                new_boxes_tuple = tuple(sorted(new_boxes))
                new_player = (
                    bx,
                    by,
                )  # after pushing, player is at the box's old location
                # deadlock prune (fast check)
                if _is_corner_deadlock(new_boxes_tuple):
                    continue
                new_g = g + 1  # one push
                state_key = (new_boxes_tuple, new_player)
                # seen with better g?
                if state_key in best_g and best_g[state_key] <= new_g:
                    continue
                best_g[state_key] = new_g
                new_h = _heuristic_push(new_boxes_tuple)
                new_f = new_g + new_h
                heapq.heappush(
                    heap,
                    (
                        new_f,
                        counter,
                        (new_boxes_tuple, new_player, new_g, actions + [move_char]),
                    ),
                )
                counter += 1

    # no solution found
    print("No solution found by A*")


"""Read command"""


def readCommand(argv):
    from optparse import OptionParser

    parser = OptionParser()
    parser.add_option(
        "-l",
        "--level",
        dest="sokobanLevels",
        help="level file to play (in sokobanLevels/ or boxobanLevels/)",
        default="level1.txt",
    )
    parser.add_option(
        "--boxoban",
        action="store_true",
        dest="boxoban",
        help="enable boxoban mode (load from boxobanLevels/ and pick index)",
        default=False,
    )
    parser.add_option(
        "-n",
        "--index",
        dest="levelIndex",
        type="int",
        help="index of level inside a Boxoban file (0-based)",
        default=0,
    )
    args = dict()
    options, _ = parser.parse_args(argv)

    if options.boxoban:

        def parse_boxoban_levels(path):
            levels = []
            current = []
            with open(path, "r") as f:
                for raw in f:
                    line = raw.rstrip("\n")
                    if line.startswith(";"):
                        if current:
                            # remove trailing empty lines
                            while current and current[-1] == "":
                                current.pop()
                            if current:
                                levels.append(current)
                            current = []
                        # header line -> skip
                        continue
                    # keep exact spacing (Boxoban uses spaces)
                    current.append(line)
                if current:
                    while current and current[-1] == "":
                        current.pop()
                    if current:
                        levels.append(current)
            return levels

        file_path = "boxobanLevels/" + options.sokobanLevels
        levels = parse_boxoban_levels(file_path)
        idx = options.levelIndex
        if idx < 0 or idx >= len(levels):
            raise IndexError("Boxoban level index out of range: %d" % idx)
        # transferToGameState strips newlines already, pass lines as read
        layout = levels[idx]
    else:
        with open("sokobanLevels/" + options.sokobanLevels, "r") as f:
            layout = f.readlines()

    args["layout"] = layout
    args["method"] = options.agentMethod
    return args


if __name__ == "__main__":
    
    time_start = time.time()
    layout, method = readCommand(sys.argv[1:]).values()
    gameState = transferToGameState(layout)
    posWalls = PosOfWalls(gameState)
    posGoals = PosOfGoals(gameState)
    aStarSearch()
    time_end = time.time()
    print("Runtime of %s: %.2f second." % (method, time_end - time_start))
