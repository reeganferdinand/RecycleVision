import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import Home from './pages/Home';
import Dashboard from './pages/Dashboard';
import SinglePrediction from './pages/SinglePrediction';
import MultiplePrediction from './pages/MultiplePrediction';
import FolderPrediction from './pages/FolderPrediction';
import MunicipalDispatch from './pages/MunicipalDispatch';
import ProjectInfo from './pages/ProjectInfo';
import { fetchHealth } from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [apiOnline, setApiOnline] = useState(false);

  useEffect(() => {
    // Check backend health
    fetchHealth().then((res) => {
      if (res && res.status === 'healthy') {
        setApiOnline(true);
      }
    });

    const interval = setInterval(() => {
      fetchHealth().then((res) => {
        setApiOnline(res && res.status === 'healthy');
      });
    }, 10000);

    return () => clearInterval(interval);
  }, []);

  const renderContent = () => {
    switch (activeTab) {
      case 'home':
        return <Home setActiveTab={setActiveTab} />;
      case 'dashboard':
        return <Dashboard />;
      case 'single':
        return <SinglePrediction />;
      case 'batch':
        return <MultiplePrediction />;
      case 'folder':
        return <FolderPrediction />;
      case 'dispatch':
        return <MunicipalDispatch />;
      case 'info':
        return <ProjectInfo />;
      default:
        return <Dashboard />;
    }
  };

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100 font-sans selection:bg-emerald-500/30 selection:text-emerald-300">
      {/* Sidebar */}
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} apiOnline={apiOnline} />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0 min-h-screen overflow-x-hidden">
        {/* Top Header */}
        <Header activeTab={activeTab} />

        {/* Page Content */}
        <main className="flex-1 p-6 sm:p-8 overflow-y-auto">{renderContent()}</main>
      </div>
    </div>
  );
}
