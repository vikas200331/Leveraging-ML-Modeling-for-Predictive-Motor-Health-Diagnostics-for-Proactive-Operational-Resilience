from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import pickle
import numpy as np
import json
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = "your_secret_key"

# Load ML model with compatibility handling
model = None
try:
    import sklearn
    print(f"Scikit-learn version: {sklearn.__version__}")
    
    # Try loading with allow_pickle
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✓ Model loaded successfully!")
    print(f"Model type: {type(model)}")
    
except Exception as e:
    print(f"⚠ WARNING: Could not load model.pkl")
    print(f"Error: {e}")
    print("The application will run but predictions will show as 'Model Not Available'")
    model = None

MAX_FUEL_EFFICIENCY = 50.0

# Thresholds for sensors (Simple Heuristic for "Which sensor fault?")
THRESHOLDS = {
    'temperature': 90.0,
    'vibration_magnitude': 0.8,
    'rpm_stress': 1000000, # e.g. High RPM * Torque
    'fuel_efficiency': 10.0 # Low efficiency
}

def get_db_connection():
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    return conn

# ----------------- Home -----------------
@app.route('/')
def home():
    if 'user_id' in session:
        if session.get('is_admin'):
            return redirect(url_for('admin_dashboard'))
        return redirect(url_for('user_dashboard'))
    return render_template('login.html') # Redirect home to login commonly

# ----------------- Auth -----------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = generate_password_hash(request.form['password'])
        conn = get_db_connection()
        try:
            conn.execute('INSERT INTO users (username,email,password) VALUES (?,?,?)',
                         (username,email,password))
            conn.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or Email already exists', 'danger')
        finally:
            conn.close()
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        conn.close()
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['is_admin'] = user['is_admin']
            if user['is_admin']:
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('user_dashboard'))
        else:
            flash('Invalid credentials', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully', 'success')
    return redirect(url_for('login'))

# ----------------- Profile -----------------
@app.route('/profile')
def profile():
    if 'user_id' not in session: return redirect(url_for('login'))
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    conn.close()
    return render_template('profile.html', user=user)

@app.route('/update_profile', methods=['POST'])
def update_profile():
    if 'user_id' not in session: return redirect(url_for('login'))
    
    new_username = request.form.get('new_username')
    new_password = request.form.get('new_password')
    confirm_password = request.form.get('confirm_password')
    
    conn = get_db_connection()
    try:
        if new_username:
            conn.execute('UPDATE users SET username = ? WHERE id = ?', (new_username, session['user_id']))
            session['username'] = new_username
            
        if new_password:
            if new_password != confirm_password:
                flash("Passwords do not match", "danger")
                return redirect(url_for('profile'))
            hashed = generate_password_hash(new_password)
            conn.execute('UPDATE users SET password = ? WHERE id = ?', (hashed, session['user_id']))
            
        conn.commit()
        flash("Profile updated successfully", "success")
    except sqlite3.IntegrityError:
        flash("Username already taken", "danger")
    finally:
        conn.close()
        
    return redirect(url_for('profile'))

# ----------------- User Dashboard & Predict -----------------
@app.route('/user/dashboard')
def user_dashboard():
    if 'user_id' not in session or session.get('is_admin'):
        return redirect(url_for('login'))
    
    # Fetch History for Graph
    conn = get_db_connection()
    history = conn.execute('''
        SELECT timestamp, result, vibration_magnitude, faulty_sensor 
        FROM predictions 
        WHERE user_id = ? 
        ORDER BY id ASC LIMIT 50
    ''', (session['user_id'],)).fetchall()
    conn.close()
    
    # Convert row objects to dict for JSON serialization
    history_list = [dict(row) for row in history]
    history_json = json.dumps(history_list)
    
    return render_template('user_dashboard.html', 
                           username=session['username'], 
                           history_json=history_json,
                           latest_result=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session: return redirect(url_for('login'))
    
    # Get inputs
    try:
        temp = float(request.form['temperature'])
        rpm = float(request.form['rpm'])
        fuel = float(request.form['fuel_efficiency'])
        torque = float(request.form['torque'])
        power = float(request.form['power_output'])
        op_mode = request.form['operational_mode']
        vib_x = float(request.form['vibration_x'])
        vib_y = float(request.form['vibration_y'])
        vib_z = float(request.form['vibration_z'])
    except ValueError:
        flash("Invalid input values", "danger")
        return redirect(url_for('user_dashboard'))

    # Encode Mode
    mode_mapping = {'Idle':0, 'Cruising':1, 'Heavy Load':2}
    op_mode_encoded = mode_mapping.get(op_mode, 0)

    # Features
    # Note: Ensure these match training exactly
    power_torque_ratio = power / (torque+1e-6)
    rpm_stress = rpm * torque
    thermal_load = temp * rpm
    efficiency_drop = MAX_FUEL_EFFICIENCY - fuel
    vib_mag = (vib_x**2 + vib_y**2 + vib_z**2)**0.5

    X_input = np.array([[temp, rpm, fuel, torque, power, 
                         op_mode_encoded, vib_mag, 
                         power_torque_ratio, rpm_stress, thermal_load, efficiency_drop]])
    
    # Predict
    if model:
        try:
            prediction = model.predict(X_input)[0]
            result_str = "FAULT" if prediction == 1 else "NORMAL"
        except Exception as e:
            print(f"Prediction error: {e}")
            result_str = "ERROR"
    else:
        result_str = "MODEL_NOT_LOADED"
        flash("⚠ ML Model not available. Please retrain the model with current scikit-learn version.", "warning")

    # Faulty Sensor Logic (Simulated based on thresholds)
    faulty_sensor = "Unknown"
    if result_str == "FAULT":
        if temp > THRESHOLDS['temperature']: faulty_sensor = "Temperature Sensor"
        elif vib_mag > THRESHOLDS['vibration_magnitude']: faulty_sensor = "Vibration Sensor"
        elif fuel < THRESHOLDS['fuel_efficiency']: faulty_sensor = "Fuel Injector"
        else: faulty_sensor = "General Engine Stress"
        
        # Simulate "Email/Message Alert"
        print(f"ALERT: Sending email to user for {faulty_sensor} failure.")
    
    # Save to DB
    conn = get_db_connection()
    conn.execute('''
        INSERT INTO predictions (user_id, temperature, rpm, fuel_efficiency, torque, 
                               power_output, vibration_magnitude, result, faulty_sensor)
        VALUES (?,?,?,?,?,?,?,?,?)
    ''', (session['user_id'], temp, rpm, fuel, torque, power, vib_mag, result_str, faulty_sensor))
    conn.commit()
    conn.close()
    
    # Re-render dashboard with new data
    # (Copying dashboard logic here effectively, or redirecting. 
    #  Ideally we redirect, but we want to pass the 'latest_result'. 
    #  So we will render the template directly.)
    
    conn = get_db_connection()
    history = conn.execute('''
        SELECT timestamp, result, vibration_magnitude, faulty_sensor 
        FROM predictions 
        WHERE user_id = ? 
        ORDER BY id ASC LIMIT 50
    ''', (session['user_id'],)).fetchall()
    conn.close()
    
    history_list = [dict(row) for row in history]
    history_json = json.dumps(history_list)
    
    latest_result = {
        'result': result_str,
        'faulty_sensor': faulty_sensor if result_str == "FAULT" else None
    }
    
    return render_template('user_dashboard.html', 
                           username=session['username'], 
                           history_json=history_json,
                           latest_result=latest_result)

# ----------------- Feedback -----------------
@app.route('/feedback', methods=['POST'])
def feedback():
    if 'user_id' not in session: return redirect(url_for('login'))
    
    motor_id = request.form.get('motor_id','Unknown')
    rating = int(request.form.get('rating', 5))
    comment = request.form.get('comment','')
    
    conn = get_db_connection()
    conn.execute('INSERT INTO feedback (user_id,motor_id,rating,comment) VALUES (?,?,?,?)',
                 (session['user_id'],motor_id,rating,comment))
    conn.commit()
    conn.close()
    
    flash('Feedback submitted successfully!', 'success')
    return redirect(url_for('user_dashboard'))

# ----------------- Admin -----------------
@app.route('/admin/dashboard')
def admin_dashboard():
    if 'user_id' not in session or session.get('is_admin') != 1:
        flash("Unauthorized access", "danger")
        return redirect(url_for('login'))

    conn = get_db_connection()
    # Updated to fetch creation time if available (using simple join if needed, or just raw)
    # The 'feedback' table now has 'created_at' in init_db, but logic here assumes it might exist.
    # We will SELECT * to be safe.
    
    users = conn.execute("SELECT id, username, email, is_admin FROM users").fetchall()

    feedbacks = conn.execute("""
        SELECT feedback.id, users.username, feedback.motor_id,
               feedback.rating, feedback.comment, feedback.created_at
        FROM feedback
        JOIN users ON feedback.user_id = users.id
        ORDER BY feedback.id DESC
    """).fetchall()

    # Fetch recent faults for Admin monitoring
    recent_faults = conn.execute("""
        SELECT p.timestamp, u.username, p.faulty_sensor, p.vibration_magnitude, p.temperature
        FROM predictions p
        JOIN users u ON p.user_id = u.id
        WHERE p.result = 'FAULT'
        ORDER BY p.timestamp DESC LIMIT 10
    """).fetchall()

    conn.close()

    return render_template(
        'admin_dashboard.html',
        username=session['username'],
        users=users,
        feedbacks=feedbacks,
        recent_faults=recent_faults
    )

if __name__ == "__main__":
    app.run(debug=True)
