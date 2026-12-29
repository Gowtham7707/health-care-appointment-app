import React, { useState, useEffect } from 'react';
import './App.css';

const getApiBase = () => {
  if (window.ENV && window.ENV.API_URL && window.ENV.API_URL !== "DYNAMIC") {
    return window.ENV.API_URL;
  }
  return `${window.location.protocol}//${window.location.hostname}:8000/api`;
};

const API_BASE = getApiBase();

export default function App() {
  const [doctors, setDoctors] = useState([]);
  const [appointments, setAppointments] = useState([]);
  const [backendVersion, setBackendVersion] = useState('Connecting...');
  const [form, setForm] = useState({
    patient_name: '',
    patient_phone: '',
    doctor_id: '',
    appointment_date: '',
    time_slot: '10:00 AM'
  });
  const [status, setStatus] = useState({ type: '', text: '' });

  const fetchData = async () => {
    try {
      const docRes = await fetch(`${API_BASE}/doctors`);
      const docData = await docRes.json();
      setDoctors(docData.doctors || []);
      setBackendVersion(docData.version || 'v1.0-STABLE');

      const appRes = await fetch(`${API_BASE}/appointments`);
      const appData = await appRes.json();
      setAppointments(appData || []);
    } catch (err) {
      setBackendVersion('API Offline');
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  const getInitials = (name) => {
    return name
      .replace('Dr. ', '')
      .split(' ')
      .map((n) => n[0])
      .join('')
      .toUpperCase();
  };

  const handleSelectDoctor = (doctorId) => {
    setForm({ ...form, doctor_id: String(doctorId) });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setStatus({ type: '', text: 'Scheduling appointment...' });

    try {
      const res = await fetch(`${API_BASE}/appointments`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...form,
          doctor_id: parseInt(form.doctor_id, 10)
        })
      });
      const data = await res.json();

      if (res.ok) {
        setStatus({ type: 'success', text: 'Appointment confirmed and logged in hospital registry.' });
        setForm({ ...form, patient_name: '', patient_phone: '' });
        fetchData();
      } else {
        setStatus({ type: 'error', text: data.detail || 'Unable to book slot.' });
      }
    } catch (err) {
      setStatus({ type: 'error', text: 'Network error connecting to backend.' });
    }
  };

  return (
    <div>
      {/* Top Clinical Navigation Bar */}
      <nav className="navbar">
        <div className="brand">
          <div className="brand-icon">+</div>
          <div>
            <h1>Gowtham Medical Multispeciality Care Center</h1>
            <p>Outpatient Clinical Portal & Specialist Registry</p>
          </div>
        </div>
        <div className="version-pill">
          <span className="status-dot"></span>
          <span>Backend: {backendVersion}</span>
        </div>
      </nav>

      <main className="container">
        {/* Step 1: Interactive Doctor Cards */}
        <div className="section-header">
          <h2>1. Select an Available Specialist</h2>
          <p>Click any doctor card below to auto-fill your consultation request</p>
        </div>

        <div className="doctors-grid">
          {doctors.map((doc) => {
            const isSelected = String(doc.id) === String(form.doctor_id);
            return (
              <div
                key={doc.id}
                className={`doctor-card ${isSelected ? 'selected' : ''}`}
                onClick={() => handleSelectDoctor(doc.id)}
              >
                <div>
                  <div className="doc-top">
                    <div className="doc-avatar">{getInitials(doc.name)}</div>
                    <div>
                      <div className="doc-name">{doc.name}</div>
                      <span className="doc-specialty">{doc.specialty}</span>
                    </div>
                  </div>
                  <div className="doc-details">
                    <div><strong>Department:</strong> {doc.department}</div>
                    <div><strong>OPD Days:</strong> {doc.available_days}</div>
                  </div>
                </div>

                <div className="doc-footer">
                  <span className="doc-fee">${doc.consultation_fee}</span>
                  <button type="button" className="select-btn">
                    {isSelected ? 'Selected ✓' : 'Select Doctor'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        {/* Step 2: Booking Form & Live Registry */}
        <div className="workspace-grid">
          {/* Left Panel: Booking Form */}
          <div className="card-panel">
            <h3>2. Patient Appointment Details</h3>
            <form onSubmit={handleSubmit}>
              <div className="form-group">
                <label>Patient Full Name</label>
                <input
                  required
                  className="form-control"
                  placeholder="e.g. Aarav Patel"
                  value={form.patient_name}
                  onChange={(e) => setForm({ ...form, patient_name: e.target.value })}
                />
              </div>

              <div className="form-group">
                <label>Contact Number</label>
                <input
                  required
                  className="form-control"
                  placeholder="e.g. +91 98765 43210"
                  value={form.patient_phone}
                  onChange={(e) => setForm({ ...form, patient_phone: e.target.value })}
                />
              </div>

              <div className="form-group">
                <label>Consulting Specialist</label>
                <select
                  required
                  className="form-control"
                  value={form.doctor_id}
                  onChange={(e) => setForm({ ...form, doctor_id: e.target.value })}
                >
                  <option value="">-- Choose Specialist --</option>
                  {doctors.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.specialty})
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-group">
                <label>Preferred Date</label>
                <input
                  required
                  type="date"
                  className="form-control"
                  value={form.appointment_date}
                  onChange={(e) => setForm({ ...form, appointment_date: e.target.value })}
                />
              </div>

              <div className="form-group">
                <label>OPD Time Slot</label>
                <select
                  className="form-control"
                  value={form.time_slot}
                  onChange={(e) => setForm({ ...form, time_slot: e.target.value })}
                >
                  <option value="09:00 AM">09:00 AM (Morning Shift)</option>
                  <option value="10:00 AM">10:00 AM (Morning Shift)</option>
                  <option value="11:30 AM">11:30 AM (Mid-Day)</option>
                  <option value="02:00 PM">02:00 PM (Afternoon Shift)</option>
                  <option value="04:30 PM">04:30 PM (Evening OPD)</option>
                </select>
              </div>

              <button type="submit" className="submit-btn">
                Confirm OPD Booking
              </button>
            </form>

            {status.text && (
              <div className={`alert-box ${status.type === 'success' ? 'alert-success' : 'alert-error'}`}>
                {status.text}
              </div>
            )}
          </div>

          {/* Right Panel: Scheduled Appointments */}
          <div className="card-panel">
            <h3>Live OPD Appointment Registry</h3>
            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Patient</th>
                    <th>Specialist</th>
                    <th>Schedule</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {appointments.length === 0 ? (
                    <tr>
                      <td colSpan="4" style={{ textAlign: 'center', color: '#64748b', padding: '24px' }}>
                        No appointments booked yet.
                      </td>
                    </tr>
                  ) : (
                    appointments.map((app) => (
                      <tr key={app.id}>
                        <td>
                          <strong>{app.patient_name}</strong>
                          <div style={{ fontSize: '12px', color: '#64748b' }}>{app.patient_phone}</div>
                        </td>
                        <td>
                          <div>{app.doctor_name}</div>
                          <div style={{ fontSize: '12px', color: '#0369a1' }}>{app.specialty}</div>
                        </td>
                        <td>
                          <div>{String(app.appointment_date).split('T')[0]}</div>
                          <div style={{ fontSize: '12px', color: '#64748b' }}>{app.time_slot}</div>
                        </td>
                        <td>
                          <span className="badge-confirmed">{app.status}</span>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

