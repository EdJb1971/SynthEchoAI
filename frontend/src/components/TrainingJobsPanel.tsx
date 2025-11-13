import React, { useState, useEffect } from 'react';
import { voiceApi } from '../api/voiceApi';
import { TrainingJobStatusResponse } from '../types/api';
import DOMPurify from 'dompurify';

const DUMMY_JOB_IDS = [
    "a7b8c9d0-e1f2-3g4h-5i6j-7k8l9m0n1o2p", 
    "123e4567-e89b-12d3-a456-426614174000",
    "f8e7d6c5-b4a3-21e0-d987-6543210fedcb",
];

const TrainingJobsPanel: React.FC = () => {
    const [jobs, setJobs] = useState<TrainingJobStatusResponse[]>([]);
    const [selectedJob, setSelectedJob] = useState<TrainingJobStatusResponse | null>(null);
    const [isLoading, setIsLoading] = useState<boolean>(true);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        const fetchJobs = async () => {
            setIsLoading(true);
            setError(null);
            try {
                const fetchedJobsPromises = DUMMY_JOB_IDS.map(id => voiceApi.getTrainingJobStatus(id));
                const fetchedJobs = await Promise.all(fetchedJobsPromises);
                setJobs(fetchedJobs);
            } catch (err) {
                console.error('Failed to fetch training jobs:', err);
                setError('Failed to load training job statuses.');
            } finally {
                setIsLoading(false);
            }
        };
        fetchJobs();

        const interval = setInterval(fetchJobs, 5000);
        return () => clearInterval(interval);
    }, []);

    const handleJobSelect = (jobId: string) => {
        const job = jobs.find(j => j.job_id === jobId);
        setSelectedJob(job || null);
    };

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-4xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Training Job Management</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {DOMPurify.sanitize(error)}
                </div>
            )}

            {isLoading ? (
                <p className="text-purple-300 text-lg animate-pulse">Loading training jobs...</p>
            ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    <div>
                        <h3 className="text-xl font-semibold text-gray-200 mb-4">Active Jobs</h3>
                        {jobs.length === 0 ? (
                            <p className="text-gray-400">No training jobs found.</p>
                        ) : (
                            <ul className="space-y-2 max-h-96 overflow-y-auto custom-scrollbar">
                                {jobs.map((job) => (
                                    <li
                                        key={job.job_id}
                                        className={`p-3 rounded-md cursor-pointer transition duration-150 ease-in-out
                                                    ${selectedJob?.job_id === job.job_id ? 'bg-purple-700 text-white shadow-md' : 'bg-gray-700 hover:bg-gray-600 text-gray-200'}`}
                                        onClick={() => handleJobSelect(job.job_id)}
                                    >
                                        <div className="flex justify-between items-center">
                                            <span className="font-medium">{DOMPurify.sanitize(job.job_id.substring(0, 8))}...</span>
                                            <span className={`px-2 py-1 rounded-full text-xs font-semibold
                                                              ${job.status === 'RUNNING' ? 'bg-blue-500' :
                                                                job.status === 'COMPLETED' ? 'bg-green-500' :
                                                                job.status === 'FAILED' ? 'bg-red-500' : 'bg-gray-500'}`}>
                                                {DOMPurify.sanitize(job.status)}
                                            </span>
                                        </div>
                                        <div className="w-full bg-gray-600 rounded-full h-2 mt-2">
                                            <div
                                                className="bg-purple-500 h-2 rounded-full"
                                                style={{ width: `${job.progress * 100}%` }}
                                            ></div>
                                        </div>
                                        <p className="text-xs text-gray-400 mt-1">Progress: {(job.progress * 100).toFixed(1)}%</p>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </div>

                    <div>
                        <h3 className="text-xl font-semibold text-gray-200 mb-4">Job Details</h3>
                        {selectedJob ? (
                            <div className="bg-gray-700 p-4 rounded-md shadow-inner max-h-96 overflow-y-auto custom-scrollbar">
                                <p className="text-lg font-bold text-purple-300 mb-2">Job ID: {DOMPurify.sanitize(selectedJob.job_id)}</p>
                                <p className="text-gray-300 mb-1"><strong>Status:</strong> {DOMPurify.sanitize(selectedJob.status)}</p>
                                <p className="text-gray-300 mb-1"><strong>Progress:</strong> {(selectedJob.progress * 100).toFixed(1)}%</p>
                                {selectedJob.estimated_completion && (
                                    <p className="text-gray-300 mb-1"><strong>Estimated Completion:</strong> {DOMPurify.sanitize(selectedJob.estimated_completion)}</p>
                                )}
                                <h4 className="text-md font-semibold text-gray-200 mt-4 mb-2">Logs:</h4>
                                <pre className="bg-gray-900 p-3 rounded-md text-sm text-gray-300 whitespace-pre-wrap break-words">
                                    {DOMPurify.sanitize(selectedJob.logs)}
                                </pre>
                            </div>
                        ) : (
                            <p className="text-gray-400">Select a job from the list to view its details.</p>
                        )}
                    </div>
                </div>
            )}
        </div>
    );
};

export default TrainingJobsPanel;
