import React, { useEffect, useRef } from 'react';
import L from 'leaflet';

// Helper: Haversine distance in km
export function calculateDistance(lat1, lon1, lat2, lon2) {
  const R = 6371; // Earth radius in km
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos((lat1 * Math.PI) / 180) *
    Math.cos((lat2 * Math.PI) / 180) *
    Math.sin(dLon / 2) *
    Math.sin(dLon / 2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  return Math.round(R * c * 10) / 10;
}

export const COIMBATORE_HOTSPOTS = [
  { name: 'Coimbatore (Town Hall)', lat: 11.0009, lng: 76.9634, label: 'Central CCMC' },
  { name: 'RS Puram', lat: 11.0116, lng: 76.9507, label: 'West Zone' },
  { name: 'Gandhipuram', lat: 11.0183, lng: 76.9644, label: 'North Zone' },
  { name: 'Peelamedu', lat: 11.0267, lng: 77.0112, label: 'Avinashi Rd' },
  { name: 'Singanallur', lat: 10.9992, lng: 77.0264, label: 'East MRF' },
  { name: 'Saravanampatti', lat: 11.0827, lng: 76.9942, label: 'IT Corridor' },
  { name: 'Kuniyamuthur', lat: 10.9631, lng: 76.9472, label: 'South Zone' },
];

export default function MunicipalMap({
  userCoords,
  onLocationSelect,
  zones = [],
  collectors = [],
  onSelectZone,
  onSelectCollector,
}) {
  const mapContainerRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const userMarkerRef = useRef(null);
  const markersLayerRef = useRef(null);

  // Default center: Coimbatore
  const defaultCenter = [11.0168, 76.9558];

  // Initialize Map
  useEffect(() => {
    if (!mapContainerRef.current) return;
    if (mapInstanceRef.current) return; // already initialized

    const map = L.map(mapContainerRef.current, {
      center: defaultCenter,
      zoom: 12,
      zoomControl: true,
    });

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '© OpenStreetMap contributors',
    }).addTo(map);

    const markersLayer = L.layerGroup().addTo(map);
    markersLayerRef.current = markersLayer;
    mapInstanceRef.current = map;

    // Handle map click
    map.on('click', (e) => {
      const { lat, lng } = e.latlng;
      handlePinPlacement(lat, lng, 'Selected Location on Map', map);
    });

    return () => {
      map.remove();
      mapInstanceRef.current = null;
    };
  }, []);

  // Place or Move Pin and trigger callback
  const handlePinPlacement = (lat, lng, addressLabel, map = mapInstanceRef.current) => {
    if (!map) return;

    // Find nearest municipal zone
    let nearestZone = zones[0];
    let minZoneDist = Infinity;
    zones.forEach((z) => {
      if (z.lat && z.lng) {
        const d = calculateDistance(lat, lng, z.lat, z.lng);
        if (d < minZoneDist) {
          minZoneDist = d;
          nearestZone = z;
        }
      }
    });

    // Find nearest collector
    let nearestCol = collectors[0];
    let minColDist = Infinity;
    collectors.forEach((c) => {
      if (c.lat && c.lng) {
        const d = calculateDistance(lat, lng, c.lat, c.lng);
        if (d < minColDist) {
          minColDist = d;
          nearestCol = c;
        }
      }
    });

    const displayZoneDist = minZoneDist !== Infinity ? minZoneDist : 0.8;
    const displayColDist = minColDist !== Infinity ? minColDist : 1.2;

    // Update / create user marker
    const userIcon = L.divIcon({
      className: 'custom-user-pin',
      html: `
        <div style="position:relative; display:flex; align-items:center; justify-content:center;">
          <div style="width:28px; height:28px; background:radial-gradient(circle, #38bdf8 0%, #0284c7 100%); border:3px solid #ffffff; border-radius:50%; box-shadow:0 0 15px #38bdf8; display:flex; align-items:center; justify-content:center; color:#ffffff; font-size:12px; font-weight:bold;">📍</div>
        </div>
      `,
      iconSize: [28, 28],
      iconAnchor: [14, 14],
    });

    if (userMarkerRef.current) {
      userMarkerRef.current.setLatLng([lat, lng]);
      userMarkerRef.current.setPopupContent(`
        <div style="padding:6px; font-size:12px; color:#ffffff; min-width:180px;">
          <strong style="color:#38bdf8; font-size:13px;">📍 Your Pickup Point</strong>
          <p style="margin:4px 0 6px; color:#cbd5e1;">${addressLabel}</p>
          <div style="border-top:1px solid #334155; padding-top:4px; font-size:11px; color:#94a3b8;">
            Nearest: <strong style="color:#ffffff;">${nearestZone?.name || 'CCMC Central Ward'}</strong> (${displayZoneDist} km)
          </div>
        </div>
      `);
      userMarkerRef.current.openPopup();
    } else {
      const marker = L.marker([lat, lng], { icon: userIcon }).addTo(map);
      marker.bindPopup(`
        <div style="padding:6px; font-size:12px; color:#ffffff; min-width:180px;">
          <strong style="color:#38bdf8; font-size:13px;">📍 Your Pickup Point</strong>
          <p style="margin:4px 0 6px; color:#cbd5e1;">${addressLabel}</p>
          <div style="border-top:1px solid #334155; padding-top:4px; font-size:11px; color:#94a3b8;">
            Nearest: <strong style="color:#ffffff;">${nearestZone?.name || 'CCMC Central Ward'}</strong> (${displayZoneDist} km)
          </div>
        </div>
      `).openPopup();
      userMarkerRef.current = marker;
    }

    if (onLocationSelect) {
      onLocationSelect({
        lat,
        lng,
        address: addressLabel,
        nearestZone,
        nearestCollector: nearestCol,
        distanceToZone: displayZoneDist,
        distanceToCollector: displayColDist,
      });
    }
  };

  // Render Municipal Zones & Collectors on the map
  useEffect(() => {
    if (!mapInstanceRef.current || !markersLayerRef.current) return;
    const layer = markersLayerRef.current;
    layer.clearLayers();

    // 1. Municipal Wards (CCMC)
    zones.forEach((z) => {
      if (!z.lat || !z.lng) return;

      const wardIcon = L.divIcon({
        className: 'custom-ward-pin',
        html: `
          <div style="background:#1e1b4b; border:2px solid #818cf8; width:26px; height:26px; border-radius:8px; display:flex; align-items:center; justify-content:center; box-shadow:0 4px 6px -1px rgba(0,0,0,0.4); font-size:12px; cursor:pointer;" title="${z.name}">
            🏛️
          </div>
        `,
        iconSize: [26, 26],
        iconAnchor: [13, 13],
      });

      const m = L.marker([z.lat, z.lng], { icon: wardIcon }).addTo(layer);
      m.bindPopup(`
        <div style="padding:6px; font-size:12px; color:#ffffff; min-width:220px;">
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="font-size:14px;">🏛️</span>
            <strong style="color:#a5b4fc; font-size:12px;">${z.name}</strong>
          </div>
          <p style="margin:4px 0; color:#cbd5e1; font-size:11px;">📍 ${z.office}</p>
          <p style="margin:2px 0; color:#94a3b8; font-size:11px;">Officer: <strong>${z.officer || 'CCMC Inspector'}</strong></p>
          <div style="margin-top:6px; padding-top:6px; border-top:1px solid #334155; display:flex; justify-content:space-between; align-items:center;">
            <a href="tel:${z.phone}" style="color:#38bdf8; text-decoration:none; font-weight:bold; font-size:11px;">📞 ${z.phone}</a>
          </div>
        </div>
      `);

      m.on('click', () => {
        if (onSelectZone) onSelectZone(z);
      });
    });

    // 2. Verified Collectors & Facilities
    collectors.forEach((c) => {
      if (!c.lat || !c.lng) return;

      const colIcon = L.divIcon({
        className: 'custom-collector-pin',
        html: `
          <div style="background:#064e3b; border:2px solid #34d399; width:26px; height:26px; border-radius:8px; display:flex; align-items:center; justify-content:center; box-shadow:0 4px 6px -1px rgba(0,0,0,0.4); font-size:12px; cursor:pointer;" title="${c.name}">
            🚚
          </div>
        `,
        iconSize: [26, 26],
        iconAnchor: [13, 13],
      });

      const m = L.marker([c.lat, c.lng], { icon: colIcon }).addTo(layer);
      m.bindPopup(`
        <div style="padding:6px; font-size:12px; color:#ffffff; min-width:220px;">
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="font-size:14px;">🚚</span>
            <strong style="color:#6ee7b7; font-size:12px;">${c.name}</strong>
          </div>
          <p style="margin:4px 0; color:#cbd5e1; font-size:11px;">${c.agency}</p>
          <p style="margin:2px 0; color:#94a3b8; font-size:11px;">📍 ${c.address}</p>
          <p style="margin:2px 0; color:#10b981; font-size:11px; font-weight:bold;">⚡ Response: ${c.response_time}</p>
        </div>
      `);

      m.on('click', () => {
        if (onSelectCollector) onSelectCollector(c);
      });
    });
  }, [zones, collectors]);

  // Jump to specific hotspot
  const jumpToHotspot = (spot) => {
    if (!mapInstanceRef.current) return;
    mapInstanceRef.current.flyTo([spot.lat, spot.lng], 14, { duration: 1.2 });
    handlePinPlacement(spot.lat, spot.lng, `${spot.name}, Coimbatore`);
  };

  return (
    <div className="space-y-3">
      {/* City & Hotspot Quick Buttons */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-slate-300">Quick Jump to Coimbatore Locations:</span>
          <span className="text-[11px] text-emerald-400 font-medium">Click map to pin custom spot</span>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {COIMBATORE_HOTSPOTS.map((spot, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => jumpToHotspot(spot)}
              className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] font-medium text-slate-200 border border-slate-700/80 hover:border-emerald-500/50 transition-all flex items-center gap-1"
            >
              <span>📍 {spot.name}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Map Canvas */}
      <div className="relative border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
        <div ref={mapContainerRef} className="w-full h-80 z-0 bg-slate-950" />

        {/* Floating Map Legend */}
        <div className="absolute bottom-3 left-3 z-[1000] bg-slate-900/90 backdrop-blur-md border border-slate-800 rounded-xl p-2.5 text-[11px] space-y-1 shadow-lg pointer-events-none">
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-sky-400" />
            <span className="text-slate-300 font-medium">Your Selected Point</span>
          </div>
          <div className="flex items-center gap-2">
            <span>🏛️</span>
            <span className="text-slate-300 font-medium">CCMC Municipal Ward</span>
          </div>
          <div className="flex items-center gap-2">
            <span>🚚</span>
            <span className="text-slate-300 font-medium">Garbage Collector Depot</span>
          </div>
        </div>
      </div>
    </div>
  );
}
