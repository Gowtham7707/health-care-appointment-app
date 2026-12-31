import React, { useState, useEffect, useRef } from 'react';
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

  const [chatOpen, setChatOpen] = useState(true);
  const [chatInput, setChatInput] = useState('');
  const [selectedImage, setSelectedImage] = useState(null);
  const [chatLoading, setChatLoading] = useState(false);
  const [messages, setMessages] = useState([
    {
      sender: 'bot',
      text: 'Hello! I am the CityCare AI Assistant. Describe your symptoms, upload a medical photo, view appointments, or ask me to book a doctor!'
    }
  ]);

  const appointmentSectionRef = useRef(null);

  const fetchData = async () => {
    try {
      const docRes = await fetch(`${API_BASE}/doctors`);
      const docData = await docRes.json();
      setDoctors(docData.doctors || []);
      setBackendVersion(docData.version || 'Connected');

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

  const getInitials = (name) =>
    name.replace('Dr. ', '').split(' ').map((n) => n[0]).join('').toUpperCase();

  const handleSubmit = async (e) => {
    e.preventDefault();
    setStatus({ type: '', text: 'Scheduling appointment...' });

    try {
      const res = await fetch(`${API_BASE}/appointments`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...form, doctor_id: parseInt(form.doctor_id, 10) })
      });
      const data = await res.json();

      if (res.ok) {
        setStatus({ type: 'success', text: 'Appointment confirmed and logged in registry.' });
        setForm({ ...form, patient_name: '', patient_phone: '' });
        fetchData();
      } else {
        setStatus({ type: 'error', text: data.detail || 'Unable to book slot.' });
      }
    } catch (err) {
      setStatus({ type: 'error', text: 'Network error connecting to backend.' });
    }
  };

  const handleImageUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onloadend = () => setSelectedImage(reader.result);
    reader.readAsDataURL(file);
  };

  const sendChatMessage = async (e) => {
    e.preventDefault();
    if (!chatInput.trim() && !selectedImage) return;

    const displayMsg = chatInput || '[Uploaded Image for Analysis]';
    setMessages((prev) => [...prev, { sender: 'user', text: displayMsg, image: selectedImage }]);

    const payload = { message: chatInput, image_base64: selectedImage };
    setChatInput('');
    setSelectedImage(null);
    setChatLoading(true);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();

      if (res.ok) {
        setMessages((prev) => [...prev, { sender: 'bot', text: data.reply }]);
        if (data.booking_confirmed) {
          fetchData();
        }
        if (data.show_appointment_table && appointmentSectionRef.current) {
          appointmentSectionRef.current.scrollIntoView({ behavior: 'smooth' });
        }
      } else {
        setMessages((prev) => [...prev, { sender: 'bot', text: `Error: ${data.detail}` }]);
      }
    } catch (err) {
      setMessages((prev) => [...prev, { sender: 'bot', text: 'Unable to reach AI Assistant.' }]);
    } finally {
      setChatLoading(false);
    }
  };

  return (
    <div>
      <nav className="navbar">
        <div className="brand">
          <div className="brand-icon">+</div>
          <div>
            <h1>CityCare Medical Center</h1>
            <p>AI-Assisted Outpatient Portal &amp; Specialist Registry</p>
          </div>
        </div>
        <div className="version-pill">
          <span className="status-dot"></span>
          <span>Backend: {backendVersion}</span>
        </div>
      </nav>

      <main className="container">
        <div className="section-header">
          <h2>1. Available Hospital Specialists</h2>
          <p>Click any doctor card to select them, or ask the AI Assistant in the bottom-right corner</p>
        </div>

        <div className="doctors-grid">
          {doctors.map((doc) => {
            const isSelected = String(doc.id) === String(form.doctor_id);
            return (
              <div
                key={doc.id}
                className={`doctor-card ${isSelected ? 'selected' : ''}`}
                onClick={() => setForm({ ...form, doctor_id: String(doc.id) })}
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
                    {isSelected ? 'Selected' : 'Select Doctor'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
        <div className="workspace-grid" ref={appointmentSectionRef}>
          <div className="card-panel">
            <h3>2. Book OPD Appointment</h3>
            <form onSubmit={handleSubmit}>
              <div className="form-group">
                <label>Patient Full Name</label>
                <input required className="form-control" placeholder="e.g. Aarav Patel"
                  value={form.patient_name} onChange={(e) => setForm({ ...form, patient_name: e.target.value })} />
              </div>
              <div className="form-group">
                <label>Contact Number</label>
                <input required className="form-control" placeholder="e.g. +91 98765 43210"
                  value={form.patient_phone} onChange={(e) => setForm({ ...form, patient_phone: e.target.value })} />
              </div>
              <div className="form-group">
                <label>Consulting Specialist</label>
                <select required className="form-control" value={form.doctor_id}
                  onChange={(e) => setForm({ ...form, doctor_id: e.target.value })}>
                  <option value="">-- Choose Specialist --</option>
                  {doctors.map((d) => (
                    <option key={d.id} value={d.id}>{d.name} ({d.specialty})</option>
                  ))}
                </select>
              </div>
              <div className="form-group">
                <label>Preferred Date</label>
                <input required type="date" className="form-control" value={form.appointment_date}
                  onChange={(e) => setForm({ ...form, appointment_date: e.target.value })} />
              </div>
              <div className="form-group">
                <label>OPD Time Slot</label>
                <select className="form-control" value={form.time_slot}
                  onChange={(e) => setForm({ ...form, time_slot: e.target.value })}>
                  <option value="09:00 AM">09:00 AM</option>
                  <option value="10:00 AM">10:00 AM</option>
                  <option value="11:30 AM">11:30 AM</option>
                  <option value="02:00 PM">02:00 PM</option>
                  <option value="04:30 PM">04:30 PM</option>
                </select>
              </div>
              <button type="submit" className="submit-btn">Confirm OPD Booking</button>
            </form>

            {status.text && (
              <div className={`alert-box ${status.type === 'success' ? 'alert-success' : 'alert-error'}`}>
                {status.text}
              </div>
            )}
          </div>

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
                      <td colSpan="4" style={{ textAlign: 'center', padding: '24px', color: '#64748b' }}>
                        No appointments scheduled yet.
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
                        <td><span className="badge-confirmed">{app.status}</span></td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </main>

      <div className="chat-widget">
        {chatOpen && (
          <div className="chat-window">
            <div className="chat-header">
              <span>CityCare Multimodal AI</span>
              <button type="button" onClick={() => setChatOpen(false)} className="chat-close">X</button>
            </div>
            <div className="chat-body">
              {messages.map((m, idx) => (
                <div key={idx} className={`chat-bubble ${m.sender}`}>
                  {m.image && (
                    <img
                      src={m.image}
                      alt="Uploaded"
                      style={{ maxWidth: '100%', borderRadius: '8px', marginBottom: '6px' }}
                    />
                  )}
                  <div style={{ whiteSpace: 'pre-line' }}>{m.text}</div>
                </div>
              ))}
              {chatLoading && <div className="chat-bubble bot">Analyzing with AI...</div>}
            </div>
            {selectedImage && (
              <div style={{ padding: '4px 10px', background: '#e0f2fe', fontSize: '12px', display: 'flex', justifyContent: 'space-between' }}>
                <span>Image attached</span>
                <button
                  type="button"
                  onClick={() => setSelectedImage(null)}
                  style={{ border: 'none', background: 'transparent', cursor: 'pointer', color: 'red' }}
                >
                  Remove
                </button>
              </div>
            )}
            <form onSubmit={sendChatMessage} className="chat-footer">
              <label className="upload-btn" title="Upload symptom or report photo">
                +Img
                <input type="file" accept="image/*" onChange={handleImageUpload} style={{ display: 'none' }} />
              </label>
              <input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Ask symptoms, upload photo, or book..."
              />
              <button type="submit">Send</button>
            </form>
          </div>
        )}
        <button type="button" className="chat-toggle-btn" onClick={() => setChatOpen(!chatOpen)}>
          AI Health Assistant
        </button>
      </div>
    </div>
  );
}
