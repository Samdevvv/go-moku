import numpy as np
import time
import random
from typing import Tuple, List, Optional
from enum import Enum
import copy

class Player(Enum):
    EMPTY = 0
    BLACK = 1  
    WHITE = 2

class PlayerType(Enum):
    HUMAN = "human"
    AI_MINIMAX = "ai_minimax"
    RANDOM = "random"
    GREEDY = "greedy"
    WORST = "worst"

class GoMokuGame:
    """Clase principal del juego Go-Moku"""
    
    def __init__(self, board_size: int = 15):
        self.board_size = board_size
        self.board = np.zeros((board_size, board_size), dtype=int)
        self.current_player = Player.BLACK
        self.move_history = []
        self.winner = None
        
    def reset(self):
        """Reinicia el juego"""
        self.board = np.zeros((self.board_size, self.board_size), dtype=int)
        self.current_player = Player.BLACK
        self.move_history = []
        self.winner = None
        
    def is_valid_move(self, row: int, col: int) -> bool:
        """Verifica si un movimiento es válido"""
        return (0 <= row < self.board_size and 
                0 <= col < self.board_size and 
                self.board[row][col] == Player.EMPTY.value)
    
    def make_move(self, row: int, col: int) -> bool:
        """Realiza un movimiento en el tablero"""
        if not self.is_valid_move(row, col):
            return False
        
        self.board[row][col] = self.current_player.value
        self.move_history.append((row, col, self.current_player))
        
        if self.check_winner(row, col):
            self.winner = self.current_player
        else:
            self.current_player = Player.WHITE if self.current_player == Player.BLACK else Player.BLACK
        
        return True
    
    def check_winner(self, last_row: int, last_col: int) -> bool:
        """Verifica si hay un ganador después del último movimiento"""
        player = self.board[last_row][last_col]
        
        # Direcciones: horizontal, vertical, diagonal /, diagonal \
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        
        for dr, dc in directions:
            count = 1
            
            r, c = last_row + dr, last_col + dc
            while 0 <= r < self.board_size and 0 <= c < self.board_size and self.board[r][c] == player:
                count += 1
                r += dr
                c += dc
            
            r, c = last_row - dr, last_col - dc
            while 0 <= r < self.board_size and 0 <= c < self.board_size and self.board[r][c] == player:
                count += 1
                r -= dr
                c -= dc
            
            if count >= 5:
                return True
        
        return False
    
    def get_valid_moves(self) -> List[Tuple[int, int]]:
        """Obtiene todos los movimientos válidos"""
        moves = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                if self.board[i][j] == Player.EMPTY.value:
                    moves.append((i, j))
        return moves
    
    def is_game_over(self) -> bool:
        """Verifica si el juego ha terminado"""
        return self.winner is not None or len(self.get_valid_moves()) == 0
    
    def display(self):
        """Muestra el tablero en consola"""
        print("\n   ", end="")
        for i in range(self.board_size):
            print(f"{i:2}", end=" ")
        print()
        
        for i in range(self.board_size):
            print(f"{i:2} ", end="")
            for j in range(self.board_size):
                if self.board[i][j] == Player.EMPTY.value:
                    print(" .", end=" ")
                elif self.board[i][j] == Player.BLACK.value:
                    print(" ●", end=" ")
                else:
                    print(" ○", end=" ")
            print()
        print()

class Heuristics:
    """Clase con funciones heurísticas para evaluar el tablero"""
    
    @staticmethod
    def count_sequences(board: np.ndarray, player: int, length: int) -> int:
        """Cuenta las secuencias de cierta longitud para un jugador"""
        count = 0
        board_size = board.shape[0]
        
        # Horizontal
        for i in range(board_size):
            for j in range(board_size - length + 1):
                if all(board[i][j+k] == player for k in range(length)):
                    count += 1
        
        # Vertical
        for i in range(board_size - length + 1):
            for j in range(board_size):
                if all(board[i+k][j] == player for k in range(length)):
                    count += 1
        
        # Diagonal \
        for i in range(board_size - length + 1):
            for j in range(board_size - length + 1):
                if all(board[i+k][j+k] == player for k in range(length)):
                    count += 1
        
        # Diagonal /
        for i in range(board_size - length + 1):
            for j in range(length - 1, board_size):
                if all(board[i+k][j-k] == player for k in range(length)):
                    count += 1
        
        return count
    
    @staticmethod
    def evaluate_patterns(board: np.ndarray, player: int) -> int:
        """Evalúa patrones específicos en el tablero"""
        score = 0
        board_size = board.shape[0]
        opponent = 3 - player  
        
        # Patrones ofensivos
        patterns = {
            "four": 10000,      
            "open_three": 500,  
            "half_open_three": 100,  
            "open_two": 50,     
            "half_open_two": 10 
        }
        
        # Evaluar todas las líneas posibles
        for i in range(board_size):
            for j in range(board_size):
                if board[i][j] == player:
                   
                    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
                    for dr, dc in directions:
                        line = []
                        for k in range(-4, 5):
                            r, c = i + k*dr, j + k*dc
                            if 0 <= r < board_size and 0 <= c < board_size:
                                line.append(board[r][c])
                            else:
                                line.append(-1)  
                        
                        score += Heuristics._analyze_line(line, player, patterns)
        
        return score
    
    @staticmethod
    def _analyze_line(line: List[int], player: int, patterns: dict) -> int:
        """Analiza una línea para encontrar patrones"""
        score = 0
        player_count = line.count(player)
        
        if player_count >= 4:
            # Buscar cuatro en línea
            for i in range(len(line) - 3):
                if all(line[i+k] == player for k in range(4)):
                    score += patterns["four"]
        
        if player_count >= 3:
            for i in range(len(line) - 2):
                if all(line[i+k] == player for k in range(3)):
                    open_ends = 0
                    if i > 0 and line[i-1] == 0:
                        open_ends += 1
                    if i < len(line) - 3 and line[i+3] == 0:
                        open_ends += 1
                    
                    if open_ends == 2:
                        score += patterns["open_three"]
                    elif open_ends == 1:
                        score += patterns["half_open_three"]
        
        return score
    
    @staticmethod
    def center_control(board: np.ndarray, player: int) -> int:
        """Evalúa el control del centro del tablero"""
        score = 0
        center = board.shape[0] // 2
        
        for i in range(board.shape[0]):
            for j in range(board.shape[1]):
                if board[i][j] == player:
                    distance = abs(i - center) + abs(j - center)
                    score += max(0, 15 - distance)
        
        return score
    
    @staticmethod
    def blocking_score(board: np.ndarray, player: int) -> int:
        """Evalúa la capacidad de bloquear al oponente"""
        opponent = 3 - player
        score = 0
        
        score -= Heuristics.count_sequences(board, opponent, 4) * 5000
        score -= Heuristics.count_sequences(board, opponent, 3) * 200
        score -= Heuristics.count_sequences(board, opponent, 2) * 50
        
        return score
    
    @staticmethod
    def mobility(board: np.ndarray, player: int) -> int:
        """Evalúa la movilidad (número de movimientos disponibles cerca de las piezas)"""
        score = 0
        board_size = board.shape[0]
        
        for i in range(board_size):
            for j in range(board_size):
                if board[i][j] == player:
                    for di in [-1, 0, 1]:
                        for dj in [-1, 0, 1]:
                            if di == 0 and dj == 0:
                                continue
                            ni, nj = i + di, j + dj
                            if 0 <= ni < board_size and 0 <= nj < board_size:
                                if board[ni][nj] == 0:
                                    score += 1
        
        return score

class MinimaxAI:
    """Implementación del algoritmo Minimax con poda alfa-beta"""
    
    def __init__(self, max_depth: int = 4, max_time: float = 3.0, heuristics_config: dict = None):
        self.max_depth = max_depth
        self.max_time = max_time
        self.start_time = None
        self.nodes_expanded = 0
        self.max_depth_reached = 0
        
        # Configuración de heurísticas y sus pesos
        if heuristics_config is None:
            self.heuristics_config = {
                'sequences': 1.0,
                'patterns': 1.0,
                'center': 0.5,
                'blocking': 1.0,
                'mobility': 0.3
            }
        else:
            self.heuristics_config = heuristics_config
    
    def evaluate(self, game: GoMokuGame, player: int) -> float:
        """Función de evaluación que combina múltiples heurísticas"""
        if game.winner == Player(player):
            return float('inf')
        elif game.winner is not None:
            return float('-inf')
        
        score = 0
        
        if 'sequences' in self.heuristics_config:
            weight = self.heuristics_config['sequences']
            score += weight * (
                Heuristics.count_sequences(game.board, player, 4) * 1000 +
                Heuristics.count_sequences(game.board, player, 3) * 100 +
                Heuristics.count_sequences(game.board, player, 2) * 10
            )
        
        if 'patterns' in self.heuristics_config:
            weight = self.heuristics_config['patterns']
            score += weight * Heuristics.evaluate_patterns(game.board, player)
        
        if 'center' in self.heuristics_config:
            weight = self.heuristics_config['center']
            score += weight * Heuristics.center_control(game.board, player)
        
        if 'blocking' in self.heuristics_config:
            weight = self.heuristics_config['blocking']
            score += weight * Heuristics.blocking_score(game.board, player)
        
        if 'mobility' in self.heuristics_config:
            weight = self.heuristics_config['mobility']
            score += weight * Heuristics.mobility(game.board, player)
        
        return score
    
    def minimax(self, game: GoMokuGame, depth: int, alpha: float, beta: float, 
                maximizing_player: bool, player: int) -> Tuple[float, Optional[Tuple[int, int]]]:
        """Algoritmo minimax con poda alfa-beta"""
        self.nodes_expanded += 1
        self.max_depth_reached = max(self.max_depth_reached, self.max_depth - depth)
        
        if self.start_time and time.time() - self.start_time > self.max_time:
            return self.evaluate(game, player), None
        
        if depth == 0 or game.is_game_over():
            return self.evaluate(game, player), None
        
        best_move = None
        
        moves = self.get_ordered_moves(game)
        
        if maximizing_player:
            max_eval = float('-inf')
            for move in moves:
                row, col = move
                # Hacer movimiento
                game_copy = self.copy_game(game)
                game_copy.make_move(row, col)
                
                eval_score, _ = self.minimax(game_copy, depth - 1, alpha, beta, False, player)
                
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = move
                
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # Poda beta
            
            return max_eval, best_move
        else:
            min_eval = float('inf')
            for move in moves:
                row, col = move
                game_copy = self.copy_game(game)
                game_copy.make_move(row, col)
                
                eval_score, _ = self.minimax(game_copy, depth - 1, alpha, beta, True, player)
                
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = move
                
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break  
            
            return min_eval, best_move
    
    def iterative_deepening(self, game: GoMokuGame, player: int) -> Tuple[int, int]:
        """Búsqueda con profundización iterativa"""
        self.start_time = time.time()
        self.nodes_expanded = 0
        self.max_depth_reached = 0
        best_move = None
        
        for depth in range(1, self.max_depth + 1):
            if time.time() - self.start_time > self.max_time:
                break
            
            _, move = self.minimax(self.copy_game(game), depth, float('-inf'), float('inf'), True, player)
            if move:
                best_move = move
        
        return best_move if best_move else random.choice(game.get_valid_moves())
    
    def get_ordered_moves(self, game: GoMokuGame) -> List[Tuple[int, int]]:
        """Ordena los movimientos por prioridad para mejorar la poda"""
        moves = game.get_valid_moves()
        
        center = game.board_size // 2
        
        def move_priority(move):
            row, col = move
            center_dist = abs(row - center) + abs(col - center)
            
            adjacent = 0
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    r, c = row + dr, col + dc
                    if 0 <= r < game.board_size and 0 <= c < game.board_size:
                        if game.board[r][c] != 0:
                            adjacent += 1
            
            return (-adjacent, center_dist)
        
        moves.sort(key=move_priority)
        return moves[:min(len(moves), 20)]  
    
    def copy_game(self, game: GoMokuGame) -> GoMokuGame:
        """Crea una copia del juego"""
        new_game = GoMokuGame(game.board_size)
        new_game.board = game.board.copy()
        new_game.current_player = game.current_player
        new_game.move_history = game.move_history.copy()
        new_game.winner = game.winner
        return new_game

class RandomPlayer:
    """Jugador que realiza movimientos aleatorios"""
    
    def get_move(self, game: GoMokuGame) -> Tuple[int, int]:
        valid_moves = game.get_valid_moves()
        return random.choice(valid_moves) if valid_moves else None

class GreedyPlayer:
    """Jugador que toma decisiones codiciosas (greedy)"""
    
    def get_move(self, game: GoMokuGame) -> Tuple[int, int]:
        player = game.current_player.value
        best_move = None
        best_score = float('-inf')
        
        for move in game.get_valid_moves():
            row, col = move
            game_copy = self.copy_game(game)
            game_copy.board[row][col] = player
            
            score = self.evaluate_move(game_copy, row, col, player)
            
            if score > best_score:
                best_score = score
                best_move = move
        
        return best_move
    
    def evaluate_move(self, game: GoMokuGame, row: int, col: int, player: int) -> float:
        """Evalúa un movimiento de forma codiciosa"""
        score = 0
        
        # Verificar si forma secuencias
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            # Contar en ambas direcciones
            for direction in [1, -1]:
                r, c = row + direction * dr, col + direction * dc
                while (0 <= r < game.board_size and 0 <= c < game.board_size and 
                       game.board[r][c] == player):
                    count += 1
                    r += direction * dr
                    c += direction * dc
            
            score += count ** 2  
        
        return score
    
    def copy_game(self, game: GoMokuGame) -> GoMokuGame:
        """Crea una copia del juego"""
        new_game = GoMokuGame(game.board_size)
        new_game.board = game.board.copy()
        new_game.current_player = game.current_player
        new_game.move_history = game.move_history.copy()
        new_game.winner = game.winner
        return new_game

class WorstPlayer:
    """Jugador que toma las peores decisiones"""
    
    def get_move(self, game: GoMokuGame) -> Tuple[int, int]:
        player = game.current_player.value
        worst_move = None
        worst_score = float('inf')
        
        for move in game.get_valid_moves():
            row, col = move
            game_copy = self.copy_game(game)
            game_copy.board[row][col] = player
            
            score = self.evaluate_move(game_copy, row, col, player)
            
            if score < worst_score:
                worst_score = score
                worst_move = move
        
        return worst_move if worst_move else random.choice(game.get_valid_moves())
    
    def evaluate_move(self, game: GoMokuGame, row: int, col: int, player: int) -> float:
        """Evalúa un movimiento (busca el peor)"""
        score = 0
        
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for direction in [1, -1]:
                r, c = row + direction * dr, col + direction * dc
                while (0 <= r < game.board_size and 0 <= c < game.board_size and 
                       game.board[r][c] == player):
                    count += 1
                    r += direction * dr
                    c += direction * dc
            
            score += count  
        
        center = game.board_size // 2
        distance = abs(row - center) + abs(col - center)
        score -= distance * 2
        
        return score
    
    def copy_game(self, game: GoMokuGame) -> GoMokuGame:
        """Crea una copia del juego"""
        new_game = GoMokuGame(game.board_size)
        new_game.board = game.board.copy()
        new_game.current_player = game.current_player
        new_game.move_history = game.move_history.copy()
        new_game.winner = game.winner
        return new_game

class GameManager:
    """Gestor principal del juego"""
    
    def __init__(self):
        self.game = GoMokuGame()
        self.players = {}
        self.stats = {
            'games_played': 0,
            'black_wins': 0,
            'white_wins': 0,
            'draws': 0,
            'total_nodes': 0,
            'total_time': 0,
            'max_depth_reached': 0
        }
    
    def setup_players(self, black_type: PlayerType, white_type: PlayerType, 
                     ai_config: dict = None):
        """Configura los jugadores"""
        self.players[Player.BLACK] = self.create_player(black_type, ai_config)
        self.players[Player.WHITE] = self.create_player(white_type, ai_config)
    
    def create_player(self, player_type: PlayerType, ai_config: dict = None):
        """Crea un jugador según el tipo especificado"""
        if player_type == PlayerType.HUMAN:
            return None  
        elif player_type == PlayerType.AI_MINIMAX:
            if ai_config:
                return MinimaxAI(**ai_config)
            return MinimaxAI()
        elif player_type == PlayerType.RANDOM:
            return RandomPlayer()
        elif player_type == PlayerType.GREEDY:
            return GreedyPlayer()
        elif player_type == PlayerType.WORST:
            return WorstPlayer()
    
    def play_game(self, display: bool = True):
        """Juega una partida completa"""
        self.game.reset()
        start_time = time.time()
        
        while not self.game.is_game_over():
            if display:
                self.game.display()
                print(f"Turno de {'Negras (●)' if self.game.current_player == Player.BLACK else 'Blancas (○)'}")
            
            player = self.players[self.game.current_player]
            
            if player is None:  # Jugador humano
                move = self.get_human_move()
            else:
                if isinstance(player, MinimaxAI):
                    move = player.iterative_deepening(self.game, self.game.current_player.value)
                    self.stats['total_nodes'] += player.nodes_expanded
                    self.stats['max_depth_reached'] = max(self.stats['max_depth_reached'], 
                                                          player.max_depth_reached)
                else:
                    move = player.get_move(self.game)
            
            if move:
                self.game.make_move(move[0], move[1])
                if display:
                    print(f"Movimiento: ({move[0]}, {move[1]})")
        
        self.stats['games_played'] += 1
        self.stats['total_time'] += time.time() - start_time
        
        if display:
            self.game.display()
        
        if self.game.winner:
            if display:
                print(f"¡{'Negras' if self.game.winner == Player.BLACK else 'Blancas'} ganan!")
            if self.game.winner == Player.BLACK:
                self.stats['black_wins'] += 1
            else:
                self.stats['white_wins'] += 1
        else:
            if display:
                print("¡Empate!")
            self.stats['draws'] += 1
        
        return self.game.winner
    
    def get_human_move(self) -> Tuple[int, int]:
        """Obtiene el movimiento del jugador humano"""
        while True:
            try:
                move_input = input("Ingrese su movimiento (fila col): ")
                row, col = map(int, move_input.split())
                if self.game.is_valid_move(row, col):
                    return (row, col)
                else:
                    print("Movimiento inválido. Intente de nuevo.")
            except (ValueError, EOFError):
                print("Entrada inválida. Use el formato: fila col")
    
    def run_benchmark(self, configurations: List[dict], opponents: List[PlayerType], 
                     games_per_config: int = 5):
        """Ejecuta un benchmark con diferentes configuraciones"""
        results = []
        
        for config in configurations:
            config_results = {
                'config': config,
                'results': {}
            }
            
            for opponent in opponents:
                print(f"\nProbando configuración {config['name']} vs {opponent.value}")
                
                self.stats = {
                    'games_played': 0,
                    'black_wins': 0,
                    'white_wins': 0,
                    'draws': 0,
                    'total_nodes': 0,
                    'total_time': 0,
                    'max_depth_reached': 0
                }
                
                # Configurar jugadores
                ai_config = config.get('ai_config', {})
                self.setup_players(PlayerType.AI_MINIMAX, opponent, ai_config)
                
                # Jugar múltiples partidas
                for i in range(games_per_config):
                    print(f"  Juego {i+1}/{games_per_config}")
                    self.play_game(display=False)
                
                config_results['results'][opponent.value] = {
                    'games_played': self.stats['games_played'],
                    'wins': self.stats['black_wins'],
                    'losses': self.stats['white_wins'],
                    'draws': self.stats['draws'],
                    'win_rate': self.stats['black_wins'] / self.stats['games_played'] if self.stats['games_played'] > 0 else 0,
                    'avg_nodes': self.stats['total_nodes'] / self.stats['games_played'] if self.stats['games_played'] > 0 else 0,
                    'avg_time': self.stats['total_time'] / self.stats['games_played'] if self.stats['games_played'] > 0 else 0,
                    'max_depth': self.stats['max_depth_reached']
                }
            
            results.append(config_results)
        
        return results
    
    def print_benchmark_results(self, results: List[dict]):
        """Imprime los resultados del benchmark en formato tabla"""
        print("\n" + "="*80)
        print("RESULTADOS DEL BENCHMARK")
        print("="*80)
        
        opponents = list(results[0]['results'].keys())
        
        # Tabla de tasa de victoria
        print("\nTASA DE VICTORIA (%):")
        print(f"{'Configuración':<30}", end="")
        for opponent in opponents:
            print(f"{opponent:<15}", end="")
        print()
        print("-" * 80)
        
        for result in results:
            print(f"{result['config']['name']:<30}", end="")
            for opponent in opponents:
                win_rate = result['results'][opponent]['win_rate'] * 100
                print(f"{win_rate:>6.1f}%        ", end="")
            print()
        
        print("\nNODOS EXPANDIDOS (PROMEDIO):")
        print(f"{'Configuración':<30}", end="")
        for opponent in opponents:
            print(f"{opponent:<15}", end="")
        print()
        print("-" * 80)
        
        for result in results:
            print(f"{result['config']['name']:<30}", end="")
            for opponent in opponents:
                avg_nodes = result['results'][opponent]['avg_nodes']
                print(f"{avg_nodes:>10.0f}     ", end="")
            print()
        
        print("\nTIEMPO PROMEDIO POR JUEGO (segundos):")
        print(f"{'Configuración':<30}", end="")
        for opponent in opponents:
            print(f"{opponent:<15}", end="")
        print()
        print("-" * 80)
        
        for result in results:
            print(f"{result['config']['name']:<30}", end="")
            for opponent in opponents:
                avg_time = result['results'][opponent]['avg_time']
                print(f"{avg_time:>8.2f}s      ", end="")
            print()
        
        print("\nPROFUNDIDAD MÁXIMA ALCANZADA:")
        print(f"{'Configuración':<30}", end="")
        for opponent in opponents:
            print(f"{opponent:<15}", end="")
        print()
        print("-" * 80)
        
        for result in results:
            print(f"{result['config']['name']:<30}", end="")
            for opponent in opponents:
                max_depth = result['results'][opponent]['max_depth']
                print(f"{max_depth:>6}         ", end="")
            print()

def main():
    """Función principal del programa"""
    print("="*50)
    print("         GO-MOKU con IA")
    print("="*50)
    
    manager = GameManager()
    
    while True:
        print("\n1. Jugar contra la IA")
        print("2. Ver IA vs IA")
        print("3. Ejecutar Benchmark completo")
        print("4. Configurar tiempo máximo de IA")
        print("5. Salir")
        
        choice = input("\nSeleccione una opción: ")
        
        if choice == '1':
            # Jugar contra la IA
            print("\nSeleccione su color:")
            print("1. Negras (juega primero)")
            print("2. Blancas")
            
            color_choice = input("Opción: ")
            
            if color_choice == '1':
                manager.setup_players(PlayerType.HUMAN, PlayerType.AI_MINIMAX, 
                                     {'max_time': 3.0, 'max_depth': 5})
            else:
                manager.setup_players(PlayerType.AI_MINIMAX, PlayerType.HUMAN,
                                     {'max_time': 3.0, 'max_depth': 5})
            
            manager.play_game()
            
        elif choice == '2':
            # IA vs IA
            print("\nConfigurando IA vs IA...")
            manager.setup_players(PlayerType.AI_MINIMAX, PlayerType.AI_MINIMAX,
                                 {'max_time': 2.0, 'max_depth': 4})
            manager.play_game()
            
        elif choice == '3':
            # Ejecutar benchmark
            print("\nEjecutando benchmark completo...")
            print("Esto puede tomar varios minutos...")
            
            configurations = [
                {
                    'name': 'Config1: Todos los pesos = 1',
                    'ai_config': {
                        'max_time': 3.0,
                        'max_depth': 5,
                        'heuristics_config': {
                            'sequences': 1.0,
                            'patterns': 1.0,
                            'center': 1.0,
                            'blocking': 1.0,
                            'mobility': 1.0
                        }
                    }
                },
                {
                    'name': 'Config2: Énfasis en patrones',
                    'ai_config': {
                        'max_time': 3.0,
                        'max_depth': 5,
                        'heuristics_config': {
                            'sequences': 0.5,
                            'patterns': 2.0,
                            'center': 0.5,
                            'blocking': 1.5,
                            'mobility': 0.3
                        }
                    }
                },
                {
                    'name': 'Solo 1 heurística',
                    'ai_config': {
                        'max_time': 3.0,
                        'max_depth': 5,
                        'heuristics_config': {
                            'sequences': 1.0
                        }
                    }
                },
                {
                    'name': 'Con 3 heurísticas',
                    'ai_config': {
                        'max_time': 3.0,
                        'max_depth': 5,
                        'heuristics_config': {
                            'sequences': 1.0,
                            'patterns': 1.0,
                            'blocking': 1.0
                        }
                    }
                },
                {
                    'name': 'Con 5 heurísticas',
                    'ai_config': {
                        'max_time': 3.0,
                        'max_depth': 5,
                        'heuristics_config': {
                            'sequences': 1.0,
                            'patterns': 1.0,
                            'center': 1.0,
                            'blocking': 1.0,
                            'mobility': 1.0
                        }
                    }
                },
                {
                    'name': 'Tiempo máx = 1 seg',
                    'ai_config': {
                        'max_time': 1.0,
                        'max_depth': 5,
                        'heuristics_config': {
                            'sequences': 1.0,
                            'patterns': 1.0,
                            'center': 0.5,
                            'blocking': 1.0,
                            'mobility': 0.3
                        }
                    }
                },
                {
                    'name': 'Tiempo máx = 10 seg',
                    'ai_config': {
                        'max_time': 10.0,
                        'max_depth': 7,
                        'heuristics_config': {
                            'sequences': 1.0,
                            'patterns': 1.0,
                            'center': 0.5,
                            'blocking': 1.0,
                            'mobility': 0.3
                        }
                    }
                }
            ]
            
            # Oponentes a probar
            opponents = [
                PlayerType.RANDOM,
                PlayerType.GREEDY,
                PlayerType.WORST
            ]
            
            results = manager.run_benchmark(configurations, opponents, games_per_config=3)
            manager.print_benchmark_results(results)
            
        elif choice == '4':
            # Configurar tiempo máximo
            try:
                max_time = float(input("Ingrese el tiempo máximo en segundos (ej: 3.0): "))
                print(f"Tiempo máximo configurado a {max_time} segundos")
            except ValueError:
                print("Valor inválido")
                
        elif choice == '5':
            print("¡Hasta luego!")
            break
        else:
            print("Opción inválida")

if __name__ == "__main__":
    main()