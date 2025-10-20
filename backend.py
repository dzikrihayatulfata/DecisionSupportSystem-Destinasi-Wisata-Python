from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
import numpy as np

app = Flask(__name__)
# Konfigurasi session (gunakan filesystem atau redis untuk produksi)
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"
Session(app)

# Route untuk halaman home (landing page)
@app.route('/')
def home():
    return render_template('home.html')

# Route untuk halaman perhitungan AHP (redirect dari tombol hitung)
@app.route('/calculate')
def calculate():
    return render_template('index.html')

# Random Index (RI) untuk Consistency Ratio
RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}

def calculate_eigenvector(matrix, max_iterations=100, tolerance=1e-6):
    """Menghitung eigenvector menggunakan power iteration yang lebih stabil"""
    try:
        matrix = np.array(matrix, dtype=float)
        n = matrix.shape[0]
        v = np.ones(n) / n  # Vektor awal yang terdistribusi rata
        for _ in range(max_iterations):
            new_v = np.dot(matrix, v)
            new_v = new_v / np.sum(new_v) if np.sum(new_v) != 0 else new_v
            if np.linalg.norm(new_v - v) < tolerance:
                return new_v.tolist()
            v = new_v
        return v.tolist()  # Kembalikan hasil terakhir jika tidak konvergen
    except Exception as e:
        return None

def calculate_consistency(matrix, eigenvector):
    """Menghitung WSV, vector konsistensi, lambda max, CI, dan CR"""
    try:
        matrix = np.array(matrix, dtype=float)
        n = matrix.shape[0]
        eigenvector = np.array(eigenvector)
        if np.any(eigenvector == 0):
            return [0] * n, [0] * n, 0, 0, 0
        wsv = np.dot(matrix, eigenvector)
        consistency_vector = wsv / eigenvector
        lambda_max = np.mean(consistency_vector) if np.all(consistency_vector != 0) else 0
        ci = (lambda_max - n) / (n - 1) if n > 1 else 0
        ri = RI.get(n, 1.41)
        cr = ci / ri if ri > 0 else 0
        return wsv.tolist(), consistency_vector.tolist(), lambda_max, ci, cr
    except Exception:
        return [0] * matrix.shape[0], [0] * matrix.shape[0], 0, 0, 0

def calculate_saw_scores(alternative_values, criteria_weights, criteria_types):
    """Menghitung skor akhir menggunakan Simple Additive Weighting (SAW)"""
    try:
        alternative_values = np.array(alternative_values, dtype=float)
        criteria_weights = np.array(criteria_weights, dtype=float)
        num_alts, num_criteria = alternative_values.shape
        norm_matrix = np.zeros((num_alts, num_criteria))
        
        for j in range(num_criteria):
            col = alternative_values[:, j]
            if np.all(col == 0):
                norm_matrix[:, j] = 0
                continue
            if criteria_types[j] == 'benefit':
                max_val = np.max(col)
                norm_matrix[:, j] = col / max_val
            else:
                min_val = np.min(col)
                norm_matrix[:, j] = min_val / col
        
        scores = np.dot(norm_matrix, criteria_weights)
        
        rankings = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        ranked_indices = [index for index, _ in rankings]
        ranked_scores = [score for _, score in rankings]
        return scores.tolist(), ranked_indices, ranked_scores
    except Exception:
        return [], [], []

def calculate_wp_scores(alternative_values, criteria_weights, criteria_types):
    """Menghitung skor akhir menggunakan Weighted Product (WP) sesuai teori"""
    try:
        alternative_values = np.array(alternative_values, dtype=float)  # shape: (num_alts, num_criteria)
        criteria_weights = np.array(criteria_weights, dtype=float)
        
        num_alts = alternative_values.shape[0]
        scores = np.ones(num_alts)
        
        for j in range(len(criteria_weights)):
            weight = criteria_weights[j]
            values = alternative_values[:, j]
            if np.all(values == 0):
                continue
            if criteria_types[j] == 'cost':
                scores *= (values ** (-weight))
            else:
                scores *= (values ** weight)
        
        # Normalisasi skor (Vi)
        total = np.sum(scores)
        normalized_scores = scores / total if total > 0 else np.zeros(num_alts)
        
        rankings = sorted(enumerate(normalized_scores), key=lambda x: x[1], reverse=True)
        ranked_indices = [index for index, _ in rankings]
        ranked_scores = [score for _, score in rankings]
        return normalized_scores.tolist(), ranked_indices, ranked_scores
    except Exception:
        return [], [], []


@app.route('/', methods=['GET', 'POST'])
def index():
    
    #Perhitungan AHP dan WP
    # Inisialisasi session jika belum ada
    if 'state' not in session:
        session['state'] = {
            'case_study_name': '',
            'num_alternatives': 0,
            'alternative_names': [],
            'matrix_size': 0,
            'criteria_names': [],
            'criteria_types': [],
            'criteria_weights': [],  # Bobot input langsung dari user
            'pairwise_matrix': [],
            'alternative_values': []  # Menyimpan nilai alternatif untuk setiap kriteria
        }

    if request.method == 'POST':
        data = request.form
        step = data.get('step')
        try:
            if step == 'program_first':
                session['state']['case_study_name'] = data.get('case_name', '')
                return jsonify({'status': 'success', 'step': 'program_alternatives'})
            elif step == 'program_alternatives':
                session['state']['num_alternatives'] = int(data.get('num_alternatives', 0))
                session['state']['alternative_names'] = [data.get(f'alt_name_{i}', '') for i in range(session['state']['num_alternatives'])]
                if not all(session['state']['alternative_names']):
                    return jsonify({'status': 'error', 'message': 'Semua nama alternatif harus diisi.'})
                return jsonify({'status': 'success', 'step': 'program_second', 'alternative_names': session['state']['alternative_names']})
            elif step == 'program_second':
                session['state']['matrix_size'] = int(data.get('matrix_size', 0))
                if session['state']['matrix_size'] < 2:
                    return jsonify({'status': 'error', 'message': 'Jumlah kriteria harus minimal 2.'})
                session['state']['criteria_names'] = [f"Kriteria {i+1}" for i in range(session['state']['matrix_size'])]
                session['state']['criteria_types'] = ['benefit'] * session['state']['matrix_size']  # Default benefit
                return jsonify({'status': 'success', 'step': 'input_criteria', 'size': session['state']['matrix_size']})
            elif step == 'input_criteria':
                session['state']['matrix_size'] = int(data.get('matrix_size', 0))
                session['state']['criteria_names'] = [data.get(f'criteria_name_{i}', '') for i in range(session['state']['matrix_size'])]
                session['state']['criteria_types'] = [data.get(f'criteria_type_{i}', 'benefit') for i in range(session['state']['matrix_size'])]
                session['state']['criteria_weights'] = []
                for i in range(session['state']['matrix_size']):
                    weight_key = f'criteria_weight_{i}'
                    try:
                        weight = float(data.get(weight_key, 1.0))
                        if weight <= 0:
                            return jsonify({'status': 'error', 'message': 'Bobot harus positif dan lebih besar dari nol.'})
                        session['state']['criteria_weights'].append(weight)
                    except ValueError:
                        return jsonify({'status': 'error', 'message': 'Bobot harus berupa angka yang valid.'})
                if not all(session['state']['criteria_names']):
                    return jsonify({'status': 'error', 'message': 'Semua nama kriteria harus diisi.'})
                if sum(session['state']['criteria_weights']) == 0:
                    return jsonify({'status': 'error', 'message': 'Jumlah bobot tidak boleh nol.'})
                session['state']['pairwise_matrix'] = [[1 if i == j else 0 for j in range(session['state']['matrix_size'])] for i in range(session['state']['matrix_size'])]
                session['state']['alternative_values'] = [[0] * session['state']['matrix_size'] for _ in range(session['state']['num_alternatives'])]
                return jsonify({'status': 'success', 'step': 'input_pairwise', 'size': session['state']['matrix_size'], 'criteria_names': session['state']['criteria_names'], 'criteria_types': session['state']['criteria_types'], 'num_alternatives': session['state']['num_alternatives'], 'alternative_names': session['state']['alternative_names']})
            elif step == 'input_pairwise':
                for i in range(session['state']['matrix_size']):
                    for j in range(i + 1, session['state']['matrix_size']):
                        key = f'cell_{i}_{j}'
                        if key in data:
                            value = data.get(key, '')
                            try:
                                value = float(value)
                                if value <= 0:
                                    return jsonify({'status': 'error', 'message': 'Nilai harus positif dan lebih besar dari nol.'})
                                session['state']['pairwise_matrix'][i][j] = value
                                session['state']['pairwise_matrix'][j][i] = 1 / value
                            except ValueError:
                                return jsonify({'status': 'error', 'message': 'Nilai harus berupa angka yang valid.'})
                eigenvector = calculate_eigenvector(session['state']['pairwise_matrix'])
                if eigenvector is None:
                    return jsonify({'status': 'error', 'message': 'Gagal menghitung eigenvector. Matriks mungkin tidak konsisten.'})
                wsv, consistency_vector, lambda_max, ci, cr = calculate_consistency(session['state']['pairwise_matrix'], eigenvector)
                return jsonify({
                    'status': 'success',
                    'step': 'input_alternative_values',
                    'eigenvector': eigenvector,
                    'wsv': wsv,
                    'consistency_vector': consistency_vector,
                    'lambda_max': lambda_max,
                    'ci': ci,
                    'cr': cr,
                    'criteria_names': session['state']['criteria_names'],
                    'criteria_types': session['state']['criteria_types'],
                    'num_alternatives': session['state']['num_alternatives'],
                    'alternative_names': session['state']['alternative_names']
                })
            elif step == 'input_alternative_values':
                for i in range(session['state']['num_alternatives']):
                    for j in range(session['state']['matrix_size']):
                        key = f'value_{i}_{j}'
                        if key in data:
                            value = data.get(key, '')
                            try:
                                value = float(value)
                                if value <= 0:
                                    return jsonify({'status': 'error', 'message': 'Nilai harus positif dan lebih besar dari nol.'})
                                session['state']['alternative_values'][i][j] = value
                            except ValueError:
                                return jsonify({'status': 'error', 'message': 'Nilai harus berupa angka yang valid.'})
                criteria_eigenvector = calculate_eigenvector(session['state']['pairwise_matrix'])
                if criteria_eigenvector is None:
                    return jsonify({'status': 'error', 'message': 'Gagal menghitung eigenvector untuk matriks kriteria.'})
                
                # Normalisasi bobot input user
                input_weights = np.array(session['state']['criteria_weights'])
                sum_input_weights = np.sum(input_weights)
                normalized_input_weights = input_weights / sum_input_weights if sum_input_weights > 0 else np.ones_like(input_weights) / len(input_weights)
                
                # Normalisasi eigenvector AHP
                ahp_weights = np.array(criteria_eigenvector)
                sum_ahp_weights = np.sum(ahp_weights)
                normalized_ahp_weights = ahp_weights / sum_ahp_weights if sum_ahp_weights > 0 else np.ones_like(ahp_weights) / len(ahp_weights)
                
                alt_values = session['state']['alternative_values']
                types = session['state']['criteria_types']
                
                # Hitung SAW (dengan bobot input)
                saw_scores, saw_ranked_indices, saw_ranked_scores = calculate_saw_scores(alt_values, normalized_input_weights, types)
                
                # Hitung WP (dengan bobot input)
                wp_scores, wp_ranked_indices, wp_ranked_scores = calculate_wp_scores(alt_values, normalized_input_weights, types)
                
                # Hitung AHP (SAW dengan bobot AHP)
                ahp_scores, ahp_ranked_indices, ahp_ranked_scores = calculate_saw_scores(alt_values, normalized_ahp_weights, types)
                
                # Hitung AHP+SAW (rata-rata skor AHP dan SAW)
                ahp_saw_scores = (np.array(ahp_scores) + np.array(saw_scores)) / 2
                ahp_saw_rankings = sorted(enumerate(ahp_saw_scores), key=lambda x: x[1], reverse=True)
                ahp_saw_ranked_indices = [idx for idx, _ in ahp_saw_rankings]
                ahp_saw_ranked_scores = [score for _, score in ahp_saw_rankings]
                
                # Hitung AHP+WP (rata-rata skor AHP dan WP)
                ahp_wp_scores = (np.array(ahp_scores) + np.array(wp_scores)) / 2
                ahp_wp_rankings = sorted(enumerate(ahp_wp_scores), key=lambda x: x[1], reverse=True)
                ahp_wp_ranked_indices = [idx for idx, _ in ahp_wp_rankings]
                ahp_wp_ranked_scores = [score for _, score in ahp_wp_rankings]
                
                # Kumpulkan semua hasil
                methods = {
                    'saw': {
                        'scores': saw_scores,
                        'ranked_indices': saw_ranked_indices,
                        'ranked_scores': saw_ranked_scores
                    },
                    'wp': {
                        'scores': wp_scores,
                        'ranked_indices': wp_ranked_indices,
                        'ranked_scores': wp_ranked_scores
                    },
                    'ahp': {
                        'scores': ahp_scores,
                        'ranked_indices': ahp_ranked_indices,
                        'ranked_scores': ahp_ranked_scores
                    },
                    'ahp_saw': {
                        'scores': ahp_saw_scores.tolist(),
                        'ranked_indices': ahp_saw_ranked_indices,
                        'ranked_scores': ahp_saw_ranked_scores
                    },
                    'ahp_wp': {
                        'scores': ahp_wp_scores.tolist(),
                        'ranked_indices': ahp_wp_ranked_indices,
                        'ranked_scores': ahp_wp_ranked_scores
                    }
                }
                
                wsv, consistency_vector, lambda_max, ci, cr = calculate_consistency(session['state']['pairwise_matrix'], criteria_eigenvector)
                
                return jsonify({
                    'status': 'success',
                    'step': 'summary',
                    'case_name': session['state']['case_study_name'],
                    'alternative_names': session['state']['alternative_names'],
                    'criteria_names': session['state']['criteria_names'],
                    'pairwise': session['state']['pairwise_matrix'],
                    'alternative_values': session['state']['alternative_values'],
                    'eigenvector': criteria_eigenvector,
                    'wsv': wsv,
                    'consistency_vector': consistency_vector,
                    'lambda_max': lambda_max,
                    'ci': ci,
                    'cr': cr,
                    'methods': methods
                })
        except Exception as e:
            return jsonify({'status': 'error', 'message': f'Kesalahan internal: {str(e)}'})
    return render_template('index.html')
if __name__ == '__main__':
    app.run(debug=True)