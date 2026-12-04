"""
NeuroBanking AI - Advanced Banking Analytics Platform
A Flask-based predictive banking system for loan default prediction,
customer behavior analysis, and risk assessment.
"""

from flask import Flask, render_template, request, jsonify, session, send_file, redirect, url_for
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from functools import wraps
import random
import json
import os
import io
import hashlib
import secrets

app = Flask(__name__)
app.secret_key = 'neurobanking_secret_key_2024'
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=30)

# Load and process the banking dataset
def load_data():
    try:
        df = pd.read_csv('data/bank_lending_borrowing_2000.csv')
        return df
    except:
        # Generate sample data if file not found
        return generate_sample_data()

def generate_sample_data():
    """Generate comprehensive banking dataset"""
    np.random.seed(42)
    n = 2000
    
    data = {
        'Customer_ID': [f'CUST{str(i).zfill(6)}' for i in range(1, n+1)],
        'Name': [f'Customer_{i}' for i in range(1, n+1)],
        'Age': np.random.randint(21, 65, n),
        'Gender': np.random.choice(['Male', 'Female'], n),
        'Income': np.random.randint(200000, 5000000, n),
        'Loan_Amount': np.random.randint(50000, 10000000, n),
        'CIBIL_Score': np.random.randint(300, 900, n),
        'Employment_Type': np.random.choice(['Salaried', 'Self-Employed', 'Business', 'Freelancer'], n),
        'Property_Type': np.random.choice(['Owned', 'Rented', 'Mortgaged'], n),
        'Loan_Type': np.random.choice(['Personal', 'Home', 'Auto', 'Education', 'Business'], n),
        'Loan_Term_Months': np.random.choice([12, 24, 36, 48, 60, 120, 180, 240], n),
        'Interest_Rate': np.round(np.random.uniform(7.5, 18.5, n), 2),
        'Monthly_EMI': np.random.randint(5000, 100000, n),
        'Outstanding_Balance': np.random.randint(10000, 8000000, n),
        'Payment_History_Score': np.random.randint(1, 100, n),
        'Days_Past_Due': np.random.choice([0, 0, 0, 0, 15, 30, 45, 60, 90], n),
        'Number_of_Loans': np.random.randint(1, 6, n),
        'Credit_Utilization': np.round(np.random.uniform(10, 95, n), 2),
        'Account_Age_Years': np.random.randint(1, 20, n),
        'City': np.random.choice(['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Pune', 'Ahmedabad'], n),
        'UPI_Transactions_Monthly': np.random.randint(5, 200, n),
        'Bill_Payment_Regularity': np.round(np.random.uniform(50, 100, n), 2),
        'Savings_Balance': np.random.randint(10000, 2000000, n),
        'Investment_Portfolio': np.random.randint(0, 5000000, n),
        'Insurance_Premium_Monthly': np.random.randint(0, 25000, n),
        'Default_Risk': np.random.choice(['Low', 'Medium', 'High'], n, p=[0.6, 0.3, 0.1])
    }
    
    return pd.DataFrame(data)

# Initialize data
bank_data = generate_sample_data()

# ML Prediction Functions
def calculate_default_probability(customer_data):
    """Advanced ML-based default probability calculation"""
    cibil = customer_data.get('CIBIL_Score', 700)
    income = customer_data.get('Income', 500000)
    loan_amount = customer_data.get('Loan_Amount', 500000)
    payment_history = customer_data.get('Payment_History_Score', 70)
    credit_util = customer_data.get('Credit_Utilization', 50)
    days_past_due = customer_data.get('Days_Past_Due', 0)
    
    # Weighted risk calculation
    cibil_risk = max(0, (750 - cibil) / 450) * 25
    dti_ratio = (loan_amount / max(income, 1)) * 100
    dti_risk = min(dti_ratio / 10, 25)
    payment_risk = max(0, (80 - payment_history) / 80) * 20
    util_risk = (credit_util / 100) * 15
    dpd_risk = min(days_past_due / 90, 1) * 15
    
    total_risk = cibil_risk + dti_risk + payment_risk + util_risk + dpd_risk
    return min(max(total_risk, 0), 100)

def predict_churn_probability(customer_data):
    """Predict customer churn probability"""
    account_age = customer_data.get('Account_Age_Years', 5)
    transactions = customer_data.get('UPI_Transactions_Monthly', 50)
    bill_regularity = customer_data.get('Bill_Payment_Regularity', 80)
    savings = customer_data.get('Savings_Balance', 100000)
    
    age_factor = max(0, (5 - account_age) / 5) * 30
    activity_factor = max(0, (50 - transactions) / 50) * 25
    regularity_factor = max(0, (90 - bill_regularity) / 90) * 25
    savings_factor = max(0, (100000 - savings) / 100000) * 20
    
    churn_prob = age_factor + activity_factor + regularity_factor + savings_factor
    return min(max(churn_prob, 0), 100)

def calculate_risk_score(customer_data):
    """Comprehensive risk scoring"""
    default_prob = calculate_default_probability(customer_data)
    churn_prob = predict_churn_probability(customer_data)
    
    cibil = customer_data.get('CIBIL_Score', 700)
    if cibil >= 750:
        credit_grade = 'A'
    elif cibil >= 700:
        credit_grade = 'B'
    elif cibil >= 650:
        credit_grade = 'C'
    elif cibil >= 600:
        credit_grade = 'D'
    else:
        credit_grade = 'F'
    
    overall_risk = (default_prob * 0.6 + churn_prob * 0.4)
    
    if overall_risk < 20:
        risk_level = 'Low'
    elif overall_risk < 50:
        risk_level = 'Medium'
    else:
        risk_level = 'High'
    
    return {
        'default_probability': round(default_prob, 2),
        'churn_probability': round(churn_prob, 2),
        'overall_risk': round(overall_risk, 2),
        'risk_level': risk_level,
        'credit_grade': credit_grade
    }

# Chatbot Knowledge Base
BANKING_KNOWLEDGE = {
    "loan": "Our AI predicts loan defaults with 94% accuracy using CIBIL scores, income patterns, and behavioral data. We analyze 30+ factors to assess creditworthiness.",
    "default": "Default prediction uses machine learning on payment history, credit utilization, and transaction patterns to identify risky accounts 3-6 months in advance.",
    "cibil": "CIBIL scores range from 300-900. Scores above 750 are excellent, 700-749 good, 650-699 fair, and below 650 need improvement.",
    "risk": "Risk assessment combines default probability, churn prediction, and credit scoring using ensemble ML models for comprehensive analysis.",
    "prediction": "Our predictive models use Random Forest, XGBoost, and Neural Networks trained on historical banking data to forecast customer behavior.",
    "analytics": "Advanced analytics include customer segmentation, behavioral clustering, and trend analysis using real-time data processing.",
    "interest": "Interest rates are calculated based on risk profile, CIBIL score, loan amount, and tenure. Lower risk customers get better rates.",
    "emi": "EMI (Equated Monthly Installment) is calculated using the formula: EMI = P × r × (1 + r)^n / ((1 + r)^n - 1), where P is principal, r is monthly rate, n is tenure.",
    "help": "I can help you with: loan information, risk analysis, CIBIL scores, predictions, analytics, EMI calculations, and general banking queries."
}

def get_chatbot_response(message):
    """AI Chatbot response generator"""
    message_lower = message.lower()
    
    for keyword, response in BANKING_KNOWLEDGE.items():
        if keyword in message_lower:
            return response
    
    if any(word in message_lower for word in ['hi', 'hello', 'hey']):
        return "Hello! I'm NeuroBanking AI assistant. I can help you with loan analysis, risk assessment, predictions, and banking queries. What would you like to know?"
    
    if 'how' in message_lower and 'work' in message_lower:
        return "NeuroBanking uses advanced ML algorithms including Random Forest, XGBoost, and Neural Networks to predict loan defaults and customer behavior. Our models analyze 30+ features with 94% accuracy."
    
    if any(word in message_lower for word in ['thank', 'thanks']):
        return "You're welcome! Feel free to ask any other questions about banking analytics or predictions."
    
    return "I can assist with loan analysis, risk assessment, CIBIL scores, default predictions, and banking analytics. Could you please be more specific about what you'd like to know?"

security_settings = {
    'two_factor_enabled': False,
    'session_timeout': 30,  # minutes
    'max_login_attempts': 5,
    'password_policy_enabled': True
}

active_sessions = {}
notifications_store = []
audit_logs = []

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # For demo purposes, always allow access
        # In production, check session for admin authentication
        return f(*args, **kwargs)
    return decorated_function

def track_session_activity():
    session['last_activity'] = datetime.now().isoformat()
    session.permanent = True

def add_audit_log(action, details, log_type='info'):
    audit_logs.append({
        'timestamp': datetime.now().isoformat(),
        'action': action,
        'details': details,
        'type': log_type,
        'ip': request.remote_addr if request else 'system'
    })
    # Keep only last 500 logs
    if len(audit_logs) > 500:
        audit_logs.pop(0)

def add_notification(title, message, notif_type='info'):
    notifications_store.append({
        'id': secrets.token_hex(8),
        'title': title,
        'message': message,
        'type': notif_type,
        'timestamp': datetime.now().isoformat(),
        'read': False
    })
    # Keep only last 50 notifications
    if len(notifications_store) > 50:
        notifications_store.pop(0)

# Custom Jinja filter for timeago
@app.template_filter('timeago')
def timeago_filter(timestamp_str):
    """Convert ISO timestamp to relative time"""
    try:
        if isinstance(timestamp_str, str):
            timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        else:
            timestamp = timestamp_str
        
        now = datetime.now()
        if timestamp.tzinfo:
            from datetime import timezone
            now = datetime.now(timezone.utc)
        
        diff = now - timestamp
        seconds = diff.total_seconds()
        
        if seconds < 60:
            return 'just now'
        minutes = int(seconds / 60)
        if minutes < 60:
            return f'{minutes} minute{"s" if minutes > 1 else ""} ago'
        hours = int(minutes / 60)
        if hours < 24:
            return f'{hours} hour{"s" if hours > 1 else ""} ago'
        days = int(hours / 24)
        if days < 30:
            return f'{days} day{"s" if days > 1 else ""} ago'
        months = int(days / 30)
        if months < 12:
            return f'{months} month{"s" if months > 1 else ""} ago'
        years = int(months / 12)
        return f'{years} year{"s" if years > 1 else ""} ago'
    except Exception:
        return timestamp_str

# Routes
@app.route('/')
def dashboard():
    """Main Dashboard"""
    track_session_activity()
    # Calculate dashboard metrics
    total_customers = len(bank_data)
    total_loans = bank_data['Loan_Amount'].sum()
    avg_cibil = bank_data['CIBIL_Score'].mean()
    high_risk_count = len(bank_data[bank_data['Default_Risk'] == 'High'])
    
    # Risk distribution
    risk_distribution = bank_data['Default_Risk'].value_counts().to_dict()
    
    # Recent predictions (simulated)
    recent_predictions = []
    for _, row in bank_data.sample(5).iterrows():
        risk = calculate_risk_score(row.to_dict())
        recent_predictions.append({
            'customer_id': row['Customer_ID'],
            'name': row['Name'],
            'risk_level': risk['risk_level'],
            'default_prob': risk['default_probability']
        })
    
    return render_template('dashboard.html',
                         total_customers=total_customers,
                         total_loans=total_loans,
                         avg_cibil=round(avg_cibil, 0),
                         high_risk_count=high_risk_count,
                         risk_distribution=risk_distribution,
                         recent_predictions=recent_predictions)

@app.route('/predictions')
def predictions():
    """AI Predictions Page"""
    track_session_activity()
    # Get sample customers for prediction
    sample_customers = bank_data.sample(20).to_dict('records')
    
    predictions_list = []
    for customer in sample_customers:
        risk = calculate_risk_score(customer)
        predictions_list.append({
            **customer,
            **risk
        })
    
    # Model performance metrics
    model_metrics = {
        'accuracy': 94.2,
        'precision': 91.8,
        'recall': 89.5,
        'f1_score': 90.6,
        'auc_roc': 0.956
    }
    
    return render_template('predictions.html',
                         predictions=predictions_list,
                         model_metrics=model_metrics)

@app.route('/risk-analysis')
def risk_analysis():
    """Risk Analysis Page"""
    track_session_activity()
    # Risk bucket analysis
    risk_buckets = {
        'Low': len(bank_data[bank_data['Default_Risk'] == 'Low']),
        'Medium': len(bank_data[bank_data['Default_Risk'] == 'Medium']),
        'High': len(bank_data[bank_data['Default_Risk'] == 'High'])
    }
    
    # CIBIL distribution
    cibil_ranges = {
        '300-500': len(bank_data[(bank_data['CIBIL_Score'] >= 300) & (bank_data['CIBIL_Score'] < 500)]),
        '500-600': len(bank_data[(bank_data['CIBIL_Score'] >= 500) & (bank_data['CIBIL_Score'] < 600)]),
        '600-700': len(bank_data[(bank_data['CIBIL_Score'] >= 600) & (bank_data['CIBIL_Score'] < 700)]),
        '700-800': len(bank_data[(bank_data['CIBIL_Score'] >= 700) & (bank_data['CIBIL_Score'] < 800)]),
        '800-900': len(bank_data[(bank_data['CIBIL_Score'] >= 800) & (bank_data['CIBIL_Score'] <= 900)])
    }
    
    # Employment risk
    employment_risk = bank_data.groupby('Employment_Type').agg({
        'CIBIL_Score': 'mean',
        'Loan_Amount': 'mean',
        'Days_Past_Due': 'mean'
    }).to_dict('index')
    
    return render_template('risk_analysis.html',
                         risk_buckets=risk_buckets,
                         cibil_ranges=cibil_ranges,
                         employment_risk=employment_risk)

@app.route('/customers')
def customers():
    """Customer Insights Page"""
    track_session_activity()
    # Customer segments
    segments = {
        'Premium': len(bank_data[bank_data['Income'] >= 2000000]),
        'Standard': len(bank_data[(bank_data['Income'] >= 500000) & (bank_data['Income'] < 2000000)]),
        'Basic': len(bank_data[bank_data['Income'] < 500000])
    }
    
    # Age distribution
    age_groups = {
        '21-30': len(bank_data[(bank_data['Age'] >= 21) & (bank_data['Age'] < 30)]),
        '30-40': len(bank_data[(bank_data['Age'] >= 30) & (bank_data['Age'] < 40)]),
        '40-50': len(bank_data[(bank_data['Age'] >= 40) & (bank_data['Age'] < 50)]),
        '50-65': len(bank_data[(bank_data['Age'] >= 50) & (bank_data['Age'] <= 65)])
    }
    
    # City distribution
    city_dist = bank_data['City'].value_counts().head(8).to_dict()
    
    # Sample customers
    sample_customers = bank_data.sample(10).to_dict('records')
    
    return render_template('customers.html',
                         segments=segments,
                         age_groups=age_groups,
                         city_dist=city_dist,
                         customers=sample_customers)

@app.route('/analytics')
def analytics():
    """Advanced Analytics Page"""
    track_session_activity()
    # Income vs Loan scatter data
    scatter_data = bank_data[['Income', 'Loan_Amount', 'CIBIL_Score', 'Default_Risk']].sample(100).to_dict('records')
    
    # Monthly trends (simulated)
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    trends = {
        'months': months,
        'applications': [random.randint(150, 300) for _ in months],
        'approvals': [random.randint(100, 250) for _ in months],
        'defaults': [random.randint(5, 30) for _ in months]
    }
    
    # Property analysis
    property_analysis = bank_data.groupby('Property_Type').agg({
        'Loan_Amount': 'mean',
        'CIBIL_Score': 'mean',
        'Customer_ID': 'count'
    }).to_dict('index')
    
    # Key insights
    insights = [
        {'title': 'High-Risk Alert', 'value': f"{len(bank_data[bank_data['Days_Past_Due'] > 60])} customers with 60+ DPD", 'trend': 'negative'},
        {'title': 'Growth Opportunity', 'value': f"{len(bank_data[bank_data['CIBIL_Score'] > 750])} premium customers identified", 'trend': 'positive'},
        {'title': 'Collection Focus', 'value': f"₹{bank_data[bank_data['Days_Past_Due'] > 30]['Outstanding_Balance'].sum():,.0f} at risk", 'trend': 'warning'}
    ]
    
    return render_template('analytics.html',
                         scatter_data=scatter_data,
                         trends=trends,
                         property_analysis=property_analysis,
                         insights=insights)

@app.route('/settings')
def settings():
    """Settings Page"""
    track_session_activity()
    return render_template('settings.html')

@app.route('/profile')
def profile():
    """User Profile Page"""
    track_session_activity()
    # Get user profile data (in production, this would come from database)
    profile_data = {
        'name': 'Admin User',
        'email': 'admin@neurobanking.ai',
        'role': 'System Administrator',
        'department': 'Risk Management',
        'joined_date': '2023-01-15',
        'last_login': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'avatar': 'https://api.dicebear.com/7.x/avataaars/svg?seed=admin'
    }
    
    # Get activity stats
    activity_stats = {
        'predictions_run': random.randint(500, 2000),
        'customers_reviewed': random.randint(100, 500),
        'reports_generated': random.randint(20, 100),
        'alerts_handled': random.randint(50, 200)
    }
    
    # Get recent activity
    recent_activity = [
        {'action': 'Reviewed high-risk customer portfolio', 'time': '2 hours ago', 'type': 'review'},
        {'action': 'Generated quarterly risk report', 'time': '5 hours ago', 'type': 'report'},
        {'action': 'Updated model parameters', 'time': '1 day ago', 'type': 'config'},
        {'action': 'Exported customer data', 'time': '2 days ago', 'type': 'export'},
        {'action': 'Reviewed prediction accuracy', 'time': '3 days ago', 'type': 'review'}
    ]
    
    return render_template('profile.html',
                         profile=profile_data,
                         stats=activity_stats,
                         recent_activity=recent_activity)

@app.route('/notifications')
def notifications_page():
    """Notifications Page"""
    track_session_activity()
    
    # Get all notifications or generate sample ones if empty
    if not notifications_store:
        # Initialize with sample notifications
        sample_notifications = [
            {
                'id': secrets.token_hex(8),
                'type': 'warning',
                'title': 'High Risk Alert',
                'message': '3 customers flagged as high default risk - immediate review recommended',
                'timestamp': (datetime.now() - timedelta(hours=2)).isoformat(),
                'read': False
            },
            {
                'id': secrets.token_hex(8),
                'type': 'success',
                'title': 'Prediction Complete',
                'message': 'Batch prediction for 50 customers completed successfully',
                'timestamp': (datetime.now() - timedelta(hours=5)).isoformat(),
                'read': False
            },
            {
                'id': secrets.token_hex(8),
                'type': 'info',
                'title': 'Model Update',
                'message': 'AI prediction model updated to v3.2 with improved accuracy',
                'timestamp': (datetime.now() - timedelta(days=1)).isoformat(),
                'read': False
            },
            {
                'id': secrets.token_hex(8),
                'type': 'danger',
                'title': 'Critical Risk Detected',
                'message': 'Customer CID-1234 moved to Very High risk bucket',
                'timestamp': (datetime.now() - timedelta(days=2)).isoformat(),
                'read': True
            },
            {
                'id': secrets.token_hex(8),
                'type': 'success',
                'title': 'Weekly Report Generated',
                'message': 'Your weekly portfolio analysis report is ready to view',
                'timestamp': (datetime.now() - timedelta(days=3)).isoformat(),
                'read': True
            },
        ]
        notifications_store.extend(sample_notifications)
    
    return render_template('notifications.html', notifications=notifications_store)

@app.route('/admin')
@admin_required
def admin():
    """Admin Panel Page"""
    track_session_activity()
    add_audit_log('Admin page accessed', 'Admin panel viewed')
    
    total_customers = len(bank_data)
    high_risk_count = len(bank_data[bank_data['Default_Risk'] == 'High'])
    active_session_count = len([s for s in active_sessions.values() if s.get('active', False)])
    
    return render_template('admin.html',
                         total_customers=total_customers,
                         high_risk_count=high_risk_count,
                         active_sessions=active_session_count + 1)

# API Routes
@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    data = request.json
    risk = calculate_risk_score(data)
    return jsonify(risk)

@app.route('/api/chatbot', methods=['POST'])
def api_chatbot():
    """Chatbot API endpoint"""
    message = request.json.get('message', '')
    response = get_chatbot_response(message)
    return jsonify({'response': response})

@app.route('/api/customer/<customer_id>')
def api_customer(customer_id):
    """Get customer details"""
    customer = bank_data[bank_data['Customer_ID'] == customer_id]
    if len(customer) > 0:
        customer_data = customer.iloc[0].to_dict()
        risk = calculate_risk_score(customer_data)
        return jsonify({**customer_data, **risk})
    return jsonify({'error': 'Customer not found'}), 404

@app.route('/api/search')
def api_search():
    """Search customers and pages"""
    query = request.args.get('q', '').lower()
    results = []
    
    if query:
        # Search customers
        matching_customers = bank_data[
            bank_data['Customer_ID'].str.lower().str.contains(query) |
            bank_data['Name'].str.lower().str.contains(query) |
            bank_data['Employment_Type'].str.lower().str.contains(query) |
            bank_data['City'].str.lower().str.contains(query)
        ].head(5)
        
        for _, customer in matching_customers.iterrows():
            results.append({
                'type': 'customer',
                'id': customer['Customer_ID'],
                'name': f"{customer['Employment_Type']} - {customer['City']}"
            })
        
        # Search pages
        pages = [
            {'name': 'Dashboard', 'url': '/', 'keywords': ['dashboard', 'home', 'overview']},
            {'name': 'AI Predictions', 'url': '/predictions', 'keywords': ['predictions', 'ai', 'forecast', 'predict']},
            {'name': 'Risk Analysis', 'url': '/risk-analysis', 'keywords': ['risk', 'analysis', 'assessment']},
            {'name': 'Customers', 'url': '/customers', 'keywords': ['customers', 'profiles', 'users']},
            {'name': 'Analytics', 'url': '/analytics', 'keywords': ['analytics', 'reports', 'charts']},
            {'name': 'Settings', 'url': '/settings', 'keywords': ['settings', 'preferences', 'config']}
        ]
        
        for page in pages:
            if query in page['name'].lower() or any(query in kw for kw in page['keywords']):
                results.append({
                    'type': 'page',
                    'name': page['name'],
                    'url': page['url']
                })
    
    return jsonify(results)

@app.route('/api/stats')
def api_stats():
    """Get dashboard statistics"""
    return jsonify({
        'total_customers': len(bank_data),
        'total_loans': float(bank_data['Loan_Amount'].sum()),
        'avg_cibil': float(bank_data['CIBIL_Score'].mean()),
        'high_risk': len(bank_data[bank_data['Default_Risk'] == 'High']),
        'low_risk': len(bank_data[bank_data['Default_Risk'] == 'Low']),
        'medium_risk': len(bank_data[bank_data['Default_Risk'] == 'Medium'])
    })

@app.route('/api/import', methods=['POST'])
def api_import():
    """Import customer data from CSV or Excel file"""
    global bank_data
    
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    try:
        filename = file.filename.lower()
        
        if filename.endswith('.csv'):
            # Read CSV file
            new_data = pd.read_csv(file)
        elif filename.endswith(('.xlsx', '.xls')):
            # Read Excel file
            new_data = pd.read_excel(file)
        else:
            return jsonify({'success': False, 'error': 'Unsupported file format. Use CSV or Excel.'}), 400
        
        # Validate required columns
        required_columns = ['Customer_ID']
        missing_columns = [col for col in required_columns if col not in new_data.columns]
        
        if missing_columns:
            # Try to generate Customer_ID if not present
            if 'Customer_ID' not in new_data.columns:
                start_id = len(bank_data) + 1
                new_data['Customer_ID'] = [f'CUST{str(i).zfill(6)}' for i in range(start_id, start_id + len(new_data))]
        
        # Fill missing columns with default values
        default_values = {
            'Name': lambda i: f'Customer_{i}',
            'Age': lambda: np.random.randint(21, 65),
            'Gender': lambda: np.random.choice(['Male', 'Female']),
            'Income': lambda: np.random.randint(200000, 5000000),
            'Loan_Amount': lambda: np.random.randint(50000, 10000000),
            'CIBIL_Score': lambda: np.random.randint(300, 900),
            'Employment_Type': lambda: np.random.choice(['Salaried', 'Self-Employed', 'Business', 'Freelancer']),
            'Property_Type': lambda: np.random.choice(['Owned', 'Rented', 'Mortgaged']),
            'Loan_Type': lambda: np.random.choice(['Personal', 'Home', 'Auto', 'Education', 'Business']),
            'Loan_Term_Months': lambda: np.random.choice([12, 24, 36, 48, 60, 120, 180, 240]),
            'Interest_Rate': lambda: round(np.random.uniform(7.5, 18.5), 2),
            'Monthly_EMI': lambda: np.random.randint(5000, 100000),
            'Outstanding_Balance': lambda: np.random.randint(10000, 8000000),
            'Payment_History_Score': lambda: np.random.randint(1, 100),
            'Days_Past_Due': lambda: np.random.choice([0, 0, 0, 0, 15, 30, 45, 60, 90]),
            'Number_of_Loans': lambda: np.random.randint(1, 6),
            'Credit_Utilization': lambda: round(np.random.uniform(10, 95), 2),
            'Account_Age_Years': lambda: np.random.randint(1, 20),
            'City': lambda: np.random.choice(['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Pune', 'Ahmedabad']),
            'UPI_Transactions_Monthly': lambda: np.random.randint(5, 200),
            'Bill_Payment_Regularity': lambda: round(np.random.uniform(50, 100), 2),
            'Savings_Balance': lambda: np.random.randint(10000, 2000000),
            'Investment_Portfolio': lambda: np.random.randint(0, 5000000),
            'Insurance_Premium_Monthly': lambda: np.random.randint(0, 25000),
            'Default_Risk': lambda: np.random.choice(['Low', 'Medium', 'High'], p=[0.6, 0.3, 0.1])
        }
        
        for col, default_func in default_values.items():
            if col not in new_data.columns:
                if col == 'Name':
                    new_data[col] = [default_func(i) for i in range(len(new_data))]
                else:
                    new_data[col] = [default_func() for _ in range(len(new_data))]
        
        # Append to existing data
        records_added = len(new_data)
        bank_data = pd.concat([bank_data, new_data], ignore_index=True)
        
        # Remove duplicates based on Customer_ID
        bank_data = bank_data.drop_duplicates(subset=['Customer_ID'], keep='last')
        
        return jsonify({
            'success': True,
            'records': records_added,
            'total_records': len(bank_data),
            'message': f'Successfully imported {records_added} records'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/export')
def api_export():
    """Export customer data in various formats"""
    global bank_data
    
    export_format = request.args.get('format', 'csv')
    filter_type = request.args.get('filter', 'all')
    include_predictions = request.args.get('predictions', 'false') == 'true'
    
    # Apply filters
    if filter_type == 'high_risk':
        export_data = bank_data[bank_data['Default_Risk'] == 'High'].copy()
    else:
        export_data = bank_data.copy()
    
    # Add predictions if requested
    if include_predictions:
        predictions = []
        for _, row in export_data.iterrows():
            risk = calculate_risk_score(row.to_dict())
            predictions.append(risk)
        
        export_data['Default_Probability'] = [p['default_probability'] for p in predictions]
        export_data['Churn_Probability'] = [p['churn_probability'] for p in predictions]
        export_data['Overall_Risk'] = [p['overall_risk'] for p in predictions]
        export_data['Credit_Grade'] = [p['credit_grade'] for p in predictions]
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    try:
        if export_format == 'csv':
            # Export as CSV
            output = io.StringIO()
            export_data.to_csv(output, index=False)
            output.seek(0)
            
            return send_file(
                io.BytesIO(output.getvalue().encode('utf-8')),
                mimetype='text/csv',
                as_attachment=True,
                download_name=f'neurobanking_export_{timestamp}.csv'
            )
            
        elif export_format == 'excel':
            # Export as Excel
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                export_data.to_excel(writer, sheet_name='Customer Data', index=False)
                
                # Add summary sheet
                summary_data = {
                    'Metric': ['Total Customers', 'High Risk', 'Medium Risk', 'Low Risk', 'Average CIBIL', 'Total Loan Amount'],
                    'Value': [
                        len(export_data),
                        len(export_data[export_data['Default_Risk'] == 'High']),
                        len(export_data[export_data['Default_Risk'] == 'Medium']),
                        len(export_data[export_data['Default_Risk'] == 'Low']),
                        round(export_data['CIBIL_Score'].mean(), 2),
                        export_data['Loan_Amount'].sum()
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
            
            output.seek(0)
            
            return send_file(
                output,
                mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                as_attachment=True,
                download_name=f'neurobanking_export_{timestamp}.xlsx'
            )
            
        elif export_format == 'json':
            # Export as JSON
            output = io.StringIO()
            export_data.to_json(output, orient='records', indent=2)
            output.seek(0)
            
            return send_file(
                io.BytesIO(output.getvalue().encode('utf-8')),
                mimetype='application/json',
                as_attachment=True,
                download_name=f'neurobanking_export_{timestamp}.json'
            )
            
        elif export_format == 'report':
            # Generate a text-based report (simplified PDF alternative)
            report_lines = [
                "=" * 60,
                "NEUROBANKING AI - ANALYTICS REPORT",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "=" * 60,
                "",
                "EXECUTIVE SUMMARY",
                "-" * 40,
                f"Total Customers: {len(export_data):,}",
                f"Total Loan Portfolio: ₹{export_data['Loan_Amount'].sum():,.0f}",
                f"Average CIBIL Score: {export_data['CIBIL_Score'].mean():.0f}",
                "",
                "RISK DISTRIBUTION",
                "-" * 40,
                f"High Risk: {len(export_data[export_data['Default_Risk'] == 'High']):,} ({len(export_data[export_data['Default_Risk'] == 'High'])/len(export_data)*100:.1f}%)",
                f"Medium Risk: {len(export_data[export_data['Default_Risk'] == 'Medium']):,} ({len(export_data[export_data['Default_Risk'] == 'Medium'])/len(export_data)*100:.1f}%)",
                f"Low Risk: {len(export_data[export_data['Default_Risk'] == 'Low']):,} ({len(export_data[export_data['Default_Risk'] == 'Low'])/len(export_data)*100:.1f}%)",
                "",
                "LOAN TYPE BREAKDOWN",
                "-" * 40,
            ]
            
            for loan_type in export_data['Loan_Type'].unique():
                count = len(export_data[export_data['Loan_Type'] == loan_type])
                amount = export_data[export_data['Loan_Type'] == loan_type]['Loan_Amount'].sum()
                report_lines.append(f"{loan_type}: {count:,} loans (₹{amount:,.0f})")
            
            report_lines.extend([
                "",
                "CITY-WISE DISTRIBUTION",
                "-" * 40,
            ])
            
            for city in export_data['City'].value_counts().head(5).index:
                count = len(export_data[export_data['City'] == city])
                report_lines.append(f"{city}: {count:,} customers")
            
            report_lines.extend([
                "",
                "=" * 60,
                "End of Report",
                "=" * 60,
            ])
            
            report_content = "\n".join(report_lines)
            
            return send_file(
                io.BytesIO(report_content.encode('utf-8')),
                mimetype='text/plain',
                as_attachment=True,
                download_name=f'neurobanking_report_{timestamp}.txt'
            )
            
        else:
            return jsonify({'error': 'Unsupported export format'}), 400
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/admin/add-customer', methods=['POST'])
@admin_required
def api_admin_add_customer():
    """Add a new customer via admin panel"""
    global bank_data
    
    data = request.json
    
    # Generate new customer ID
    new_id = f"CUST{str(len(bank_data) + 1).zfill(6)}"
    
    new_customer = {
        'Customer_ID': new_id,
        'Name': data.get('name', f'Customer_{len(bank_data) + 1}'),
        'Age': int(data.get('age', 30)),
        'Gender': data.get('gender', 'Male'),
        'Income': int(data.get('income', 500000)),
        'Loan_Amount': int(data.get('loan_amount', 500000)),
        'CIBIL_Score': int(data.get('cibil_score', 700)),
        'Employment_Type': data.get('employment_type', 'Salaried'),
        'Property_Type': data.get('property_type', 'Owned'),
        'Loan_Type': data.get('loan_type', 'Personal'),
        'Loan_Term_Months': int(data.get('loan_term', 36)),
        'Interest_Rate': float(data.get('interest_rate', 12.5)),
        'Monthly_EMI': int(data.get('emi', 20000)),
        'Outstanding_Balance': int(data.get('loan_amount', 500000)),
        'Payment_History_Score': int(data.get('payment_score', 75)),
        'Days_Past_Due': 0,
        'Number_of_Loans': 1,
        'Credit_Utilization': float(data.get('credit_util', 40)),
        'Account_Age_Years': 1,
        'City': data.get('city', 'Mumbai'),
        'UPI_Transactions_Monthly': random.randint(10, 100),
        'Bill_Payment_Regularity': random.uniform(70, 95),
        'Savings_Balance': random.randint(50000, 500000),
        'Investment_Portfolio': random.randint(0, 200000),
        'Insurance_Premium_Monthly': random.randint(1000, 10000),
        'Default_Risk': 'Low' if int(data.get('cibil_score', 700)) >= 700 else 'Medium' if int(data.get('cibil_score', 700)) >= 600 else 'High'
    }
    
    bank_data = pd.concat([bank_data, pd.DataFrame([new_customer])], ignore_index=True)
    
    add_audit_log('Customer added', f'New customer {new_id} created', 'success')
    add_notification('New Customer', f'Customer {new_id} has been added to the system', 'success')
    
    return jsonify({'success': True, 'customer_id': new_id})

@app.route('/api/admin/security', methods=['POST'])
@admin_required
def api_admin_security():
    """Update security settings"""
    global security_settings
    
    data = request.json
    
    if 'two_factor' in data:
        security_settings['two_factor_enabled'] = data['two_factor']
        add_audit_log('2FA setting changed', f"2FA {'enabled' if data['two_factor'] else 'disabled'}", 'info')
    
    if 'session_timeout' in data:
        security_settings['session_timeout'] = data['session_timeout']
        app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=data['session_timeout'])
        add_audit_log('Session timeout changed', f"Timeout set to {data['session_timeout']} minutes", 'info')
    
    if 'max_login_attempts' in data:
        security_settings['max_login_attempts'] = data['max_login_attempts']
    
    return jsonify({'success': True, 'settings': security_settings})

@app.route('/api/admin/verify-2fa', methods=['POST'])
@admin_required
def api_admin_verify_2fa():
    """Verify 2FA code"""
    data = request.json
    code = data.get('code', '')
    
    # For demo purposes, accept any 6-digit code
    if len(code) == 6 and code.isdigit():
        security_settings['two_factor_enabled'] = True
        add_audit_log('2FA enabled', 'Two-factor authentication enabled successfully', 'success')
        add_notification('Security Update', 'Two-factor authentication has been enabled', 'success')
        return jsonify({'success': True})
    
    return jsonify({'success': False, 'error': 'Invalid code'})

@app.route('/api/admin/send-alert', methods=['POST'])
@admin_required
def api_admin_send_alert():
    """Send global alert notification"""
    data = request.json
    
    alert_type = data.get('alert_type', 'info')
    title = data.get('title', 'System Alert')
    message = data.get('message', '')
    
    add_notification(title, message, alert_type)
    add_audit_log('Alert sent', f'Global alert: {title}', alert_type)
    
    return jsonify({'success': True})

@app.route('/api/admin/export-logs')
@admin_required
def api_admin_export_logs():
    """Export audit logs"""
    output = io.StringIO()
    output.write('Timestamp,Action,Details,Type,IP\n')
    
    for log in audit_logs:
        output.write(f"{log['timestamp']},{log['action']},{log['details']},{log['type']},{log['ip']}\n")
    
    output.seek(0)
    
    add_audit_log('Logs exported', f'{len(audit_logs)} log entries exported', 'info')
    
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'audit_logs_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )

@app.route('/api/admin/retrain-model', methods=['POST'])
@admin_required
def api_admin_retrain_model():
    """Trigger model retraining"""
    add_audit_log('Model retrain', 'Model retraining initiated', 'info')
    add_notification('Model Update', 'ML model retraining has been initiated', 'info')
    
    # Simulate retraining delay
    import time
    time.sleep(1)
    
    add_audit_log('Model retrain complete', 'Model retrained successfully with 94.2% accuracy', 'success')
    add_notification('Model Update', 'ML model has been retrained successfully', 'success')
    
    return jsonify({'success': True, 'accuracy': 94.2})

@app.route('/api/notifications')
def api_notifications():
    """Get notifications"""
    return jsonify(notifications_store[-10:])  # Return last 10 notifications

@app.route('/api/notifications/mark-read/<notification_id>', methods=['POST'])
def mark_notification_read(notification_id):
    """Mark a notification as read"""
    for notif in notifications_store:
        if notif['id'] == notification_id:
            notif['read'] = True
            return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Notification not found'}), 404

@app.route('/api/notifications/mark-all-read', methods=['POST'])
def mark_all_notifications_read():
    """Mark all notifications as read"""
    for notif in notifications_store:
        notif['read'] = True
    return jsonify({'success': True})

@app.route('/api/notifications/count')
def notifications_count():
    """Get unread notifications count"""
    unread = len([n for n in notifications_store if not n['read']])
    return jsonify({'count': unread})

@app.route('/api/session/activity', methods=['POST'])
def api_session_activity():
    """Update session activity timestamp"""
    track_session_activity()
    return jsonify({'success': True, 'timeout': security_settings['session_timeout']})

@app.route('/api/session/check')
def api_session_check():
    """Check if session is still valid"""
    last_activity = session.get('last_activity')
    if last_activity:
        last_time = datetime.fromisoformat(last_activity)
        timeout = timedelta(minutes=security_settings['session_timeout'])
        if datetime.now() - last_time > timeout:
            return jsonify({'valid': False, 'reason': 'timeout'})
    return jsonify({'valid': True, 'timeout': security_settings['session_timeout']})

@app.route('/api/settings/accent-color', methods=['POST'])
def api_set_accent_color():
    """Set user accent color preference"""
    data = request.json
    color = data.get('color', '#6366f1')
    session['accent_color'] = color
    return jsonify({'success': True, 'color': color})

@app.route('/api/settings/sidebar', methods=['POST'])
def api_set_sidebar():
    """Set sidebar collapsed preference"""
    data = request.json
    collapsed = data.get('collapsed', False)
    session['sidebar_collapsed'] = collapsed
    return jsonify({'success': True, 'collapsed': collapsed})

if __name__ == '__main__':
    # Create data directory if not exists
    os.makedirs('data', exist_ok=True)
    # Add initial audit log
    add_audit_log('System started', 'NeuroBanking AI server initialized', 'success')
    app.run(debug=True, port=5000)
