import React, { useState, useEffect } from 'react';
import {
  fetchMunicipalities,
  fetchCollectors,
  predictSingleImage,
  submitPickupRequest,
  fetchPickupRequests,
} from '../services/api';
import MunicipalMap, { calculateDistance } from '../components/MunicipalMap';
import {
  Truck,
  MapPin,
  Upload,
  Camera,
  Navigation,
  Phone,
  MessageCircle,
  Building2,
  CheckCircle2,
  Clock,
  Sparkles,
  Send,
  Ticket,
  ShieldCheck,
  User,
} from 'lucide-react';

const DEFAULT_ZONES = [
  {
    id: 'cbe-townhall',
    name: 'CCMC Central Zone - Town Hall Main Office',
    lat: 11.0009,
    lng: 76.9634,
    office: 'Big Bazaar Street, Town Hall, Coimbatore - 641001',
    officer: 'A. Murugan (Zonal Health Officer)',
    phone: '+91 422 2302323',
    coverage: 'Town Hall, Ukkadam, RS Puram South, Gandhipuram South',
  },
  {
    id: 'cbe-rspuram',
    name: 'CCMC West Zone - RS Puram & DB Road',
    lat: 11.0116,
    lng: 76.9507,
    office: 'DB Road, RS Puram, Coimbatore - 641002',
    officer: 'K. Selvam (Sanitary Inspector)',
    phone: '+91 422 2541818',
    coverage: 'RS Puram, Saibaba Colony, Vadavalli, Thondamuthur Road',
  },
  {
    id: 'cbe-gandhipuram',
    name: 'CCMC North Zone - Gandhipuram Commercial Depot',
    lat: 11.0183,
    lng: 76.9644,
    office: 'Cross Cut Road, Gandhipuram, Coimbatore - 641012',
    officer: 'M. Priya (Field Sanitary Officer)',
    phone: '+91 422 2521199',
    coverage: 'Gandhipuram, Ram Nagar, Tatabad, Sivananda Colony',
  },
  {
    id: 'cbe-singanallur',
    name: 'CCMC East Zone - Singanallur & Trichy Road MRF',
    lat: 10.9992,
    lng: 77.0264,
    office: 'Trichy Road, Singanallur, Coimbatore - 641005',
    officer: 'S. Radhakrishnan (MRF Supervisor)',
    phone: '+91 422 2574100',
    coverage: 'Singanallur, Ramanathapuram, Ondipudur, Varadharajapuram',
  },
  {
    id: 'cbe-peelamedu',
    name: 'CCMC Peelamedu & Avinashi Road Clean Division',
    lat: 11.0267,
    lng: 77.0112,
    office: 'Avinashi Road, Near PSG Tech, Peelamedu, Coimbatore - 641004',
    officer: 'P. Balasubramaniam (Environmental Engineer)',
    phone: '+91 422 2596400',
    coverage: 'Peelamedu, Hope College, SITRA, Aerodrome, Hopes',
  },
  {
    id: 'cbe-saravanampatti',
    name: 'CCMC Saravanampatti & Sathy Road IT Hub',
    lat: 11.0827,
    lng: 76.9942,
    office: 'Sathy Road, Saravanampatti, Coimbatore - 641035',
    officer: 'V. Ramesh (Sanitation Inspector)',
    phone: '+91 422 2668500',
    coverage: 'Saravanampatti, Keeranatham, CHIL SEZ, Vilankurichi',
  },
  {
    id: 'cbe-kuniyamuthur',
    name: 'CCMC South Zone - Kuniyamuthur & Palakkad Road',
    lat: 10.9631,
    lng: 76.9472,
    office: 'Palakkad Main Road, Kuniyamuthur, Coimbatore - 641008',
    officer: 'N. Soundararajan (Ward Inspector)',
    phone: '+91 422 2465200',
    coverage: 'Kuniyamuthur, Kovaipudur, Sundarapuram, Kurichi',
  },
];

const DEFAULT_COLLECTORS = [
  {
    id: 'cbe-ccmc-central',
    name: 'CCMC Solid Waste Management Division',
    agency: 'Coimbatore City Municipal Corporation (Ward Health Wing)',
    type: 'Municipal Authority',
    lat: 11.0012,
    lng: 76.9630,
    distance_km: 0.8,
    phone: '+91 422 2302323',
    whatsapp: '+919442123023',
    email: 'commissioner@ccmc.gov.in',
    address: 'Big Bazaar Street, Town Hall, Coimbatore - 641001',
    accepted_types: ['all', 'trash', 'paper', 'cardboard', 'plastic', 'metal', 'biological', 'clothes', 'shoes'],
    open_hours: '06:00 AM - 08:00 PM (Daily)',
    response_time: '1 - 2 hours',
    status: 'Active & On Duty',
    rating: 4.8,
    verified: true,
    is_recommended: true,
  },
  {
    id: 'cbe-greencycle-mrf',
    name: 'GreenKovai Scrap & Dry Recyclers',
    agency: 'CCMC Licensed MRF Hub',
    type: 'Certified Scrap Collector',
    lat: 11.0185,
    lng: 76.9530,
    distance_km: 1.4,
    phone: '+91 98422 10101',
    whatsapp: '+919842210101',
    email: 'recycle@greenkovai.in',
    address: 'DB Road, RS Puram, Coimbatore - 641002',
    accepted_types: ['cardboard', 'paper', 'plastic', 'metal', 'brown glass', 'green glass', 'white glass'],
    open_hours: '07:30 AM - 07:30 PM (Mon - Sat)',
    response_time: '30 - 45 mins',
    status: 'Doorstep Pickup Active',
    rating: 4.9,
    verified: true,
    is_recommended: true,
  },
  {
    id: 'cbe-ewaste-solutions',
    name: 'Tamil Nadu Pollution Board E-Waste Depository',
    agency: 'Authorized Hazardous Waste Unit',
    type: 'Specialized Hazardous Unit',
    lat: 11.0280,
    lng: 77.0090,
    distance_km: 2.1,
    phone: '+91 422 2511200',
    whatsapp: '+919443351120',
    email: 'ewaste.cbe@tnpcb.gov.in',
    address: 'Near PSG College of Technology, Avinashi Road, Peelamedu, Coimbatore',
    accepted_types: ['battery', 'metal'],
    open_hours: '08:30 AM - 05:30 PM (Mon - Sat)',
    response_time: 'Safe Handover Schedule',
    status: 'Hazardous & Battery Certified',
    rating: 4.9,
    verified: true,
    is_recommended: false,
  },
  {
    id: 'cbe-textile-bank',
    name: 'Kovai Textile & Footwear Reclaim Bank',
    agency: 'Coimbatore Municipal Cloth & Shoe Recycling Hub',
    type: 'Textiles & Footwear Hub',
    lat: 11.0150,
    lng: 76.9720,
    distance_km: 2.2,
    phone: '+91 97890 12345',
    whatsapp: '+919789012345',
    email: 'donations@kovaireclaim.org',
    address: 'Opposite VOC Park Gate, Park Road, Coimbatore',
    accepted_types: ['clothes', 'shoes'],
    open_hours: '09:00 AM - 05:00 PM (Daily)',
    response_time: 'Same-day Doorstep Collection',
    status: 'Donation & Upcycling Open',
    rating: 4.8,
    verified: true,
    is_recommended: false,
  },
  {
    id: 'cbe-vellalore-compost',
    name: 'Vellalore Municipal Composting Yard',
    agency: 'CCMC Integrated Solid Waste Management Complex',
    type: 'Organic Composting Unit',
    lat: 10.9575,
    lng: 77.0125,
    distance_km: 3.4,
    phone: '+91 422 2618900',
    whatsapp: '+919442161890',
    email: 'vellalore.compost@ccmc.gov.in',
    address: 'Vellalore Waste Management Park, Podanur-Vellalore Road, Coimbatore',
    accepted_types: ['biological'],
    open_hours: '06:00 AM - 02:00 PM (Daily)',
    response_time: 'Morning Wet Waste Truck Schedule',
    status: 'Wet Waste Trucks Active',
    rating: 4.7,
    verified: true,
    is_recommended: false,
  },
];

export default function MunicipalDispatch() {
  // Step 1: Image & AI Classification
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [wasteType, setWasteType] = useState('Plastic');

  // Step 2: Location & Municipality
  const [locationAddress, setLocationAddress] = useState('Town Hall, Coimbatore - 641001');
  const [selectedZone, setSelectedZone] = useState('CCMC Central Zone - Town Hall Main Office');
  const [detectingGps, setDetectingGps] = useState(false);
  const [gpsCoordinates, setGpsCoordinates] = useState({ latitude: 11.0009, longitude: 76.9634 });

  // Step 3: Collectors & Municipalities
  const [zones, setZones] = useState(DEFAULT_ZONES);
  const [collectors, setCollectors] = useState(DEFAULT_COLLECTORS);
  const [selectedCollectorId, setSelectedCollectorId] = useState('cbe-ccmc-central');

  // Step 4: Contact & Dispatch
  const [contactName, setContactName] = useState('');
  const [contactPhone, setContactPhone] = useState('');
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [ticketResult, setTicketResult] = useState(null);
  const [ticketList, setTicketList] = useState([]);
  const [activeView, setActiveView] = useState('request'); // 'request' | 'tickets'

  // Load municipal data & existing tickets
  useEffect(() => {
    fetchMunicipalities()
      .then((data) => {
        if (data && data.zones && data.zones.length > 0) {
          setZones(data.zones);
          setSelectedZone(data.zones[0].name);
        }
      })
      .catch((err) => console.warn('Municipalities load warning:', err));

    fetchCollectors()
      .then((data) => {
        if (Array.isArray(data) && data.length > 0) {
          setCollectors(data);
          setSelectedCollectorId(data[0].id);
        }
      })
      .catch((err) => console.warn('Collectors load warning:', err));

    fetchPickupRequests()
      .then((tickets) => {
        if (Array.isArray(tickets)) setTicketList(tickets);
      })
      .catch((err) => console.warn('Tickets load warning:', err));
  }, []);

  // Update collectors ranking when wasteType changes
  useEffect(() => {
    if (wasteType) {
      fetchCollectors(wasteType)
        .then((data) => {
          if (Array.isArray(data) && data.length > 0) {
            setCollectors(data);
          }
        })
        .catch((err) => console.warn('Collectors update warning:', err));
    }
  }, [wasteType]);

  // Handle Map Pin placement / Hotspot click
  const handleMapLocationSelect = (loc) => {
    setGpsCoordinates({ latitude: loc.lat, longitude: loc.lng });
    setLocationAddress(loc.address || `Lat: ${loc.lat.toFixed(4)}, Lng: ${loc.lng.toFixed(4)}, Coimbatore`);
    if (loc.nearestZone) {
      setSelectedZone(loc.nearestZone.name);
    }

    // Recalculate collector distances dynamically from clicked point
    setCollectors((prev) => {
      const updated = prev.map((c) => {
        if (c.lat && c.lng) {
          const dist = calculateDistance(loc.lat, loc.lng, c.lat, c.lng);
          return { ...c, distance_km: dist };
        }
        return c;
      });

      // Sort by recommended match first, then closest distance
      updated.sort((a, b) => {
        if (a.is_recommended !== b.is_recommended) return b.is_recommended ? 1 : -1;
        return a.distance_km - b.distance_km;
      });

      if (updated.length > 0) {
        setSelectedCollectorId(updated[0].id);
      }
      return updated;
    });
  };

  // Handle Photo Upload & Run AI Prediction
  const handleFileChange = async (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setAnalyzing(true);
      setTicketResult(null);

      try {
        const res = await predictSingleImage(file);
        if (res && res.predicted_class) {
          setPrediction(res);
          setWasteType(res.predicted_class);
        }
      } catch (err) {
        console.warn('Prediction error:', err);
      } finally {
        setAnalyzing(false);
      }
    }
  };

  // GPS Geolocation Detector
  const handleDetectLocation = () => {
    if (!navigator.geolocation) {
      alert('Geolocation is not supported by your browser.');
      return;
    }
    setDetectingGps(true);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const { latitude, longitude, accuracy } = pos.coords;
        setGpsCoordinates({ latitude, longitude });
        const addr = `Coimbatore (GPS: ${latitude.toFixed(4)}° N, ${longitude.toFixed(4)}° E, ±${Math.round(accuracy)}m)`;
        setLocationAddress(addr);

        // Find nearest CCMC zone
        let nearestZone = zones[0];
        let minD = Infinity;
        zones.forEach((z) => {
          if (z.lat && z.lng) {
            const d = calculateDistance(latitude, longitude, z.lat, z.lng);
            if (d < minD) {
              minD = d;
              nearestZone = z;
            }
          }
        });
        if (nearestZone) {
          setSelectedZone(nearestZone.name);
        }
        setDetectingGps(false);
      },
      (err) => {
        console.warn('Geolocation error:', err);
        setLocationAddress('Town Hall, Big Bazaar Street, Coimbatore - 641001');
        setSelectedZone('CCMC Central Zone - Town Hall Main Office');
        setDetectingGps(false);
      },
      { timeout: 10000 }
    );
  };

  // Submit Pickup Request
  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!locationAddress) {
      alert('Please enter or select your pickup location address.');
      return;
    }
    setSubmitting(true);

    const formData = new FormData();
    if (selectedFile) formData.append('file', selectedFile);
    formData.append('waste_type', wasteType);
    formData.append('location_address', locationAddress);
    formData.append('municipality_zone', selectedZone);
    formData.append('contact_name', contactName || 'Citizen');
    formData.append('contact_phone', contactPhone || 'Not Provided');
    formData.append('collector_id', selectedCollectorId);
    formData.append('notes', notes);

    try {
      const res = await submitPickupRequest(formData);
      if (res && res.success) {
        setTicketResult(res.ticket);
        fetchPickupRequests().then((tickets) => {
          if (Array.isArray(tickets)) setTicketList(tickets);
        });
      }
    } catch (err) {
      console.error('Submission error:', err);
      alert('Failed to submit pickup request. Please try again.');
    } finally {
      setSubmitting(false);
    }
  };

  const selectedCollector =
    collectors.find((c) => c.id === selectedCollectorId) ||
    collectors[0] ||
    DEFAULT_COLLECTORS[0];

  return (
    <div className="space-y-8 max-w-6xl mx-auto pb-12">
      {/* Top Header & Navigation Tabs */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <Truck className="w-6 h-6 text-emerald-400" />
            Coimbatore Municipal Waste Reporting & Collector Dispatch
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload waste photos, choose your location on the Coimbatore map to locate nearest CCMC wards, and dispatch certified collectors.
          </p>
        </div>

        <div className="flex items-center gap-2 bg-slate-900 p-1.5 rounded-xl border border-slate-800 text-xs">
          <button
            type="button"
            onClick={() => setActiveView('request')}
            className={`px-3 py-1.5 rounded-lg font-medium transition-colors ${
              activeView === 'request'
                ? 'bg-emerald-500 text-slate-950 font-bold shadow'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            New Pickup Request
          </button>
          <button
            type="button"
            onClick={() => setActiveView('tickets')}
            className={`px-3 py-1.5 rounded-lg font-medium transition-colors flex items-center gap-1.5 ${
              activeView === 'tickets'
                ? 'bg-emerald-500 text-slate-950 font-bold shadow'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <Ticket className="w-3.5 h-3.5" />
            <span>Active Tickets ({ticketList.length})</span>
          </button>
        </div>
      </div>

      {activeView === 'tickets' ? (
        /* Active Tickets View */
        <div className="space-y-4">
          <h2 className="text-lg font-bold text-white flex items-center gap-2">
            <Ticket className="w-5 h-5 text-emerald-400" />
            Recent Municipal Pickup Tickets
          </h2>

          {ticketList.length === 0 ? (
            <div className="p-12 text-center rounded-3xl bg-slate-900 border border-slate-800 text-slate-400">
              <Truck className="w-12 h-12 mx-auto text-slate-600 mb-3" />
              <p className="text-base font-semibold text-white">No pickup tickets yet</p>
              <p className="text-xs mt-1">Submit your first waste reporting request to track dispatch status.</p>
              <button
                type="button"
                onClick={() => setActiveView('request')}
                className="mt-4 px-4 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-xs"
              >
                Create Request
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {ticketList.map((t, idx) => (
                <div
                  key={idx}
                  className="p-5 rounded-2xl bg-slate-900 border border-slate-800 space-y-3"
                >
                  <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                    <div>
                      <span className="font-mono text-xs text-emerald-400 font-bold block">
                        {t.ticket_id}
                      </span>
                      <span className="text-[11px] text-slate-500">{t.created_at}</span>
                    </div>
                    <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 flex items-center gap-1">
                      <Clock className="w-3 h-3" />
                      <span>{t.status}</span>
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-2 text-xs">
                    <div>
                      <span className="text-slate-500">Waste Item:</span>
                      <p className="font-semibold text-white">{t.waste_type}</p>
                    </div>
                    <div>
                      <span className="text-slate-500">CCMC Ward:</span>
                      <p className="font-semibold text-white">{t.municipality_zone}</p>
                    </div>
                    <div className="col-span-2">
                      <span className="text-slate-500">Pickup Location:</span>
                      <p className="text-slate-300 font-medium truncate">{t.location_address}</p>
                    </div>
                    <div className="col-span-2 p-2.5 rounded-xl bg-slate-850 border border-slate-800 flex items-center justify-between">
                      <div>
                        <span className="text-[11px] text-slate-400">Assigned Collector:</span>
                        <p className="font-bold text-white text-xs">{t.collector?.name || 'CCMC Collector'}</p>
                      </div>
                      <span className="text-[11px] font-bold text-emerald-400">ETA: {t.eta || '1 - 2 hours'}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : (
        /* New Pickup Request Form */
        <form onSubmit={handleSubmit} className="space-y-8">
          {/* Ticket Success Confirmation Banner */}
          {ticketResult && (
            <div className="p-6 rounded-3xl bg-emerald-950/40 border border-emerald-500/40 shadow-2xl space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center">
                    <CheckCircle2 className="w-6 h-6" />
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-white">Pickup Request Confirmed!</h3>
                    <p className="text-xs text-emerald-300 font-mono">
                      Ticket ID: {ticketResult.ticket_id} • Assigned: {ticketResult.collector?.name}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setTicketResult(null)}
                  className="text-xs text-slate-400 hover:text-white"
                >
                  Dismiss
                </button>
              </div>
              <p className="text-xs text-slate-300">
                Collector has been notified for pickup at <strong className="text-white">{ticketResult.location_address}</strong>.
                Estimated arrival: <strong className="text-emerald-400">{ticketResult.eta}</strong>.
              </p>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Column (Step 1 & Step 2): 6 cols */}
            <div className="lg:col-span-6 space-y-6">
              {/* Step 1: Upload Waste Image */}
              <div className="p-6 rounded-3xl bg-slate-900 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-white flex items-center gap-2">
                    <Camera className="w-4 h-4 text-emerald-400" />
                    <span>Step 1: Upload Waste Photo</span>
                  </h3>
                  <span className="text-[10px] text-emerald-400 font-semibold bg-emerald-500/10 px-2 py-0.5 rounded-full border border-emerald-500/20">
                    AI Auto-Detection
                  </span>
                </div>

                <div className="border-2 border-dashed border-slate-700 hover:border-emerald-500/40 rounded-2xl p-5 text-center bg-slate-950/40 transition-all flex flex-col items-center justify-center min-h-[170px]">
                  {previewUrl ? (
                    <div className="w-full space-y-3 flex flex-col items-center">
                      <img
                        src={previewUrl}
                        alt="Preview"
                        className="max-h-40 object-contain rounded-xl border border-slate-800"
                      />
                      {analyzing ? (
                        <div className="flex items-center gap-2 text-xs text-emerald-400">
                          <div className="w-3.5 h-3.5 border-2 border-emerald-400 border-t-transparent rounded-full animate-spin" />
                          <span>AI Analyzing garbage category...</span>
                        </div>
                      ) : prediction ? (
                        <div className="p-2.5 rounded-xl bg-slate-850 border border-slate-700 w-full text-xs flex items-center justify-between">
                          <span className="flex items-center gap-1.5 font-bold text-white">
                            <span>{prediction.icon}</span>
                            <span>{prediction.predicted_class}</span>
                          </span>
                          <span className="text-emerald-400 font-bold">{prediction.confidence}% Confidence</span>
                        </div>
                      ) : null}
                    </div>
                  ) : (
                    <div className="space-y-2">
                      <Upload className="w-7 h-7 mx-auto text-slate-500" />
                      <p className="text-xs font-semibold text-slate-300">Click to upload or take photo</p>
                      <p className="text-[11px] text-slate-500">Auto-identifies waste category & best disposal facility</p>
                    </div>
                  )}

                  <label className="mt-3 cursor-pointer px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white border border-slate-700 transition-colors">
                    <span>{previewUrl ? 'Change Photo' : 'Browse Photo'}</span>
                    <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" />
                  </label>
                </div>

                {/* Waste Category Confirmation */}
                <div className="space-y-1.5 text-xs">
                  <label className="text-slate-400 font-medium">Classified Material Type:</label>
                  <select
                    value={wasteType}
                    onChange={(e) => setWasteType(e.target.value)}
                    className="w-full bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-white text-xs focus:outline-none focus:border-emerald-500"
                  >
                    <option value="Plastic">Plastic (Bottles, Containers, Packaging)</option>
                    <option value="Cardboard">Cardboard (Boxes, Cartons)</option>
                    <option value="Paper">Paper (Newspapers, Office Sheets)</option>
                    <option value="Metal">Metal (Cans, Foil, Scrap Metal)</option>
                    <option value="Battery">Battery (Lithium, Alkaline, E-Waste)</option>
                    <option value="Biological">Biological (Organic, Food Scraps)</option>
                    <option value="Clothes">Clothes (Textiles, Garments)</option>
                    <option value="Shoes">Shoes (Footwear)</option>
                    <option value="Brown Glass">Brown Glass</option>
                    <option value="Green Glass">Green Glass</option>
                    <option value="White Glass">White Glass</option>
                    <option value="Trash">Trash (Residual Waste / Landfill)</option>
                  </select>
                </div>
              </div>

              {/* Step 2: Interactive Location Map & Municipality */}
              <div className="p-6 rounded-3xl bg-slate-900 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-white flex items-center gap-2">
                    <MapPin className="w-4 h-4 text-teal-400" />
                    <span>Step 2: Choose Location on Coimbatore Map</span>
                  </h3>
                  <span className="text-[10px] text-teal-400 font-semibold bg-teal-500/10 px-2 py-0.5 rounded-full border border-teal-500/20">
                    CCMC Ward Auto-Detect
                  </span>
                </div>

                {/* Interactive Leaflet Coimbatore Map */}
                <MunicipalMap
                  userCoords={gpsCoordinates}
                  zones={zones}
                  collectors={collectors}
                  onLocationSelect={handleMapLocationSelect}
                  onSelectZone={(zone) => setSelectedZone(zone.name)}
                  onSelectCollector={(col) => setSelectedCollectorId(col.id)}
                />

                {/* Nearest Municipality Ward Output */}
                <div className="space-y-1.5 text-xs">
                  <label className="text-slate-400 font-medium">Nearest CCMC Ward Office (Auto-Selected):</label>
                  <select
                    value={selectedZone}
                    onChange={(e) => setSelectedZone(e.target.value)}
                    className="w-full bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-white text-xs focus:outline-none focus:border-teal-500"
                  >
                    {zones.map((z) => (
                      <option key={z.id} value={z.name}>
                        {z.name}
                      </option>
                    ))}
                  </select>
                </div>

                {/* Address Input + GPS Button */}
                <div className="space-y-1.5 text-xs">
                  <div className="flex justify-between items-center">
                    <label className="text-slate-400 font-medium">Pickup Street Address / Landmark:</label>
                    <button
                      type="button"
                      onClick={handleDetectLocation}
                      disabled={detectingGps}
                      className="text-emerald-400 hover:text-emerald-300 font-semibold flex items-center gap-1 text-[11px]"
                    >
                      <Navigation className="w-3 h-3" />
                      <span>{detectingGps ? 'Locating...' : 'Use My GPS'}</span>
                    </button>
                  </div>
                  <input
                    type="text"
                    required
                    placeholder="e.g. 142 DB Road, RS Puram, Coimbatore"
                    value={locationAddress}
                    onChange={(e) => setLocationAddress(e.target.value)}
                    className="w-full bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-white text-xs placeholder-slate-500 focus:outline-none focus:border-emerald-500"
                  />
                </div>
              </div>
            </div>

            {/* Right Column (Step 3 & Step 4): 6 cols */}
            <div className="lg:col-span-6 space-y-6">
              {/* Step 3: Choose Certified Collector */}
              <div className="p-6 rounded-3xl bg-slate-900 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-white flex items-center gap-2">
                    <Building2 className="w-4 h-4 text-purple-400" />
                    <span>Step 3: Select Nearest Certified Collector</span>
                  </h3>
                  <span className="text-[11px] text-slate-400">Sorted by distance to pin</span>
                </div>

                <div className="space-y-3 max-h-[520px] overflow-y-auto pr-1">
                  {collectors.map((c) => {
                    const isSelected = selectedCollectorId === c.id;
                    const cleanPhone = (c.phone || '').replace(/[^0-9+]/g, '');
                    const cleanWhatsapp = (c.whatsapp || '').replace(/[^0-9]/g, '');
                    return (
                      <div
                        key={c.id}
                        onClick={() => setSelectedCollectorId(c.id)}
                        className={`p-4 rounded-2xl border transition-all cursor-pointer ${
                          isSelected
                            ? 'bg-emerald-500/10 border-emerald-500 shadow-md shadow-emerald-950'
                            : 'bg-slate-850/60 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-start justify-between">
                          <div>
                            <div className="flex items-center gap-2">
                              <h4 className="text-sm font-bold text-white">{c.name}</h4>
                              {c.verified && (
                                <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" title="Municipal Verified" />
                              )}
                              {c.is_recommended && (
                                <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                                  Best Match
                                </span>
                              )}
                            </div>
                            <p className="text-[11px] text-slate-400 mt-0.5">{c.agency}</p>
                          </div>

                          <div className="text-right">
                            <span className="text-xs font-bold text-emerald-400">{c.distance_km} km away</span>
                            <span className="text-[10px] text-slate-400 block mt-0.5">{c.response_time}</span>
                          </div>
                        </div>

                        <div className="mt-3 pt-3 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-xs">
                          <span className="text-[11px] text-slate-400 max-w-[260px] truncate" title={c.address}>
                            📍 {c.address}
                          </span>

                          <div className="flex items-center gap-2">
                            {/* Direct Call Button */}
                            <a
                              href={`tel:${cleanPhone}`}
                              onClick={(e) => e.stopPropagation()}
                              className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] flex items-center gap-1 border border-slate-700 transition-colors"
                            >
                              <Phone className="w-3 h-3 text-emerald-400" />
                              <span>Call</span>
                            </a>

                            {/* Direct WhatsApp Button */}
                            <a
                              href={`https://wa.me/${cleanWhatsapp}?text=${encodeURIComponent(
                                `Hello ${c.name}, I have ${wasteType} waste ready for pickup at ${locationAddress || 'my Coimbatore address'}.`
                              )}`}
                              target="_blank"
                              rel="noopener noreferrer"
                              onClick={(e) => e.stopPropagation()}
                              className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-slate-950 font-semibold text-[11px] flex items-center gap-1 transition-colors"
                            >
                              <MessageCircle className="w-3 h-3" />
                              <span>WhatsApp</span>
                            </a>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Step 4: Contact Info & Book Dispatch */}
              <div className="p-6 rounded-3xl bg-slate-900 border border-slate-800 space-y-4">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <Send className="w-4 h-4 text-emerald-400" />
                  <span>Step 4: Dispatch Official Municipal Pickup Request</span>
                </h3>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                  <div className="space-y-1.5">
                    <label className="text-slate-400 font-medium">Your Name / Resident ID:</label>
                    <input
                      type="text"
                      placeholder="e.g. Ramesh Kumar"
                      value={contactName}
                      onChange={(e) => setContactName(e.target.value)}
                      className="w-full bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-slate-400 font-medium">Contact Phone Number:</label>
                    <input
                      type="tel"
                      placeholder="e.g. +91 98765 43210"
                      value={contactPhone}
                      onChange={(e) => setContactPhone(e.target.value)}
                      className="w-full bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500"
                    />
                  </div>

                  <div className="sm:col-span-2 space-y-1.5">
                    <label className="text-slate-400 font-medium">Special Instructions / Gate Landmark:</label>
                    <input
                      type="text"
                      placeholder="e.g. Bag placed near porch gate, please ring bell."
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      className="w-full bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500"
                    />
                  </div>
                </div>

                <div className="pt-2">
                  <button
                    type="submit"
                    disabled={submitting}
                    className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-400 hover:to-teal-400 text-slate-950 font-bold text-sm shadow-lg shadow-emerald-500/20 transition-all flex items-center justify-center gap-2 disabled:opacity-50"
                  >
                    {submitting ? (
                      <>
                        <div className="w-4 h-4 border-2 border-slate-950 border-t-transparent rounded-full animate-spin" />
                        <span>Dispatching to CCMC & Collector...</span>
                      </>
                    ) : (
                      <>
                        <Truck className="w-4 h-4" />
                        <span>Dispatch Pickup Request to {selectedCollector?.name || 'Nearest Collector'}</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </form>
      )}
    </div>
  );
}
