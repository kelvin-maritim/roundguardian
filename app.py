from flask import Flask, request, Response, render_template
import sqlite3
import json
from datetime import datetime

app = Flask(__name__)
db_path = '/Users/kelvinmaritim/Dev/laravel/project/database/database.db'

@app.route('/')
def index():
  return render_template('dashboard.html')

@app.route('/define_zone')
def define_zone():
  return render_template('define_zone.html')

@app.route('/save_zone', methods=['POST'])
def save_zone():
  data = request.json
  coordinates = data.get('coordinates')
  with sqlite3.connect(db_path) as db:
    cursor = db.cursor()
    cursor.execute(
                """
                INSERT INTO Zones (coordinates, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (json.dumps(coordinates), datetime.now().isoformat(), datetime.now().isoformat()),
            )
    db.commit()
  return Response(200)




if __name__ == "__main__":
  app.run(port=5000, debug=True)