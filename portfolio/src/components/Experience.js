import React, { useRef } from 'react';
import { motion, useInView } from 'framer-motion';
import { FiBriefcase, FiCalendar, FiMapPin } from 'react-icons/fi';

const Experience = () => {
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: "-100px" });

  const experiences = [
    {
      company: 'FundeCEP',
      position: 'Desarrollador Full Stack & Analista de Datos',
      period: '2022 - Presente',
      location: 'Colombia',
      description: 'Desarrollo de sistemas web integrales y análisis de datos para optimizar procesos organizacionales. Implementación de soluciones con React, Node.js y Python.',
      achievements: [
        'Desarrollo de plataforma de gestión con reducción del 40% en tiempos de proceso',
        'Implementación de dashboards analíticos con visualización en tiempo real',
        'Automatización de reportes mediante scripts Python y análisis predictivo',
      ],
      color: 'from-blue-500 to-cyan-500',
    },
    {
      company: 'JLP Sports Supplement',
      position: 'Ingeniero de Sistemas & Desarrollador',
      period: '2020 - 2022',
      location: 'Colombia',
      description: 'Diseño e implementación de sistemas de inventario y ventas con integración de IA para predicción de demanda y optimización de stock.',
      achievements: [
        'Creación de sistema de inventario inteligente con predicción de demanda',
        'Desarrollo de API REST para integración con plataformas de e-commerce',
        'Implementación de sistema de alertas automáticas para reabastecimiento',
      ],
      color: 'from-purple-500 to-pink-500',
    },
    {
      company: 'Proyectos Freelance',
      position: 'Desarrollador Independiente',
      period: '2019 - 2020',
      location: 'Remoto',
      description: 'Desarrollo de soluciones personalizadas para diversos clientes, incluyendo sitios web, aplicaciones móviles y sistemas de gestión.',
      achievements: [
        'Más de 15 proyectos completados exitosamente',
        'Desarrollo de aplicaciones web con React y Vue.js',
        'Implementación de soluciones backend con Node.js y Python',
      ],
      color: 'from-green-500 to-teal-500',
    },
  ];

  const containerVariants = {
    hidden: { opacity: 0 },
    visible: {
      opacity: 1,
      transition: {
        staggerChildren: 0.3,
      },
    },
  };

  const itemVariants = {
    hidden: { x: -50, opacity: 0 },
    visible: {
      x: 0,
      opacity: 1,
      transition: { duration: 0.6 },
    },
  };

  return (
    <section
      id="experience"
      ref={ref}
      className="py-20 bg-white dark:bg-gray-900"
    >
      <motion.div
        variants={containerVariants}
        initial="hidden"
        animate={isInView ? "visible" : "hidden"}
        className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8"
      >
        {/* Section Title */}
        <motion.div variants={itemVariants} className="text-center mb-16">
          <h2 className="text-4xl sm:text-5xl font-bold text-gray-900 dark:text-white mb-4">
            Experiencia <span className="gradient-text">Laboral</span>
          </h2>
          <div className="w-24 h-1 bg-gradient-to-r from-blue-500 to-purple-600 mx-auto rounded-full"></div>
          <p className="mt-6 text-lg text-gray-600 dark:text-gray-400 max-w-2xl mx-auto">
            Mi trayectoria profesional en el desarrollo de software y análisis de datos
          </p>
        </motion.div>

        {/* Timeline */}
        <div className="relative">
          {/* Vertical Line */}
          <div className="hidden md:block absolute left-1/2 transform -translate-x-1/2 w-1 h-full bg-gradient-to-b from-blue-500 via-purple-500 to-green-500 rounded-full"></div>

          {/* Experience Items */}
          <div className="space-y-12">
            {experiences.map((exp, index) => (
              <motion.div
                key={index}
                variants={itemVariants}
                className={`relative flex flex-col md:flex-row items-center ${
                  index % 2 === 0 ? 'md:flex-row' : 'md:flex-row-reverse'
                }`}
              >
                {/* Content Card */}
                <div className={`w-full md:w-5/12 ${index % 2 === 0 ? 'md:pr-12' : 'md:pl-12'}`}>
                  <motion.div
                    whileHover={{ scale: 1.02, y: -5 }}
                    className="bg-gradient-to-br from-gray-50 to-white dark:from-gray-800 dark:to-gray-700 p-6 rounded-2xl shadow-lg hover:shadow-2xl transition-all duration-300 border border-gray-200 dark:border-gray-600"
                  >
                    {/* Company Badge */}
                    <div className={`inline-block px-4 py-1 rounded-full bg-gradient-to-r ${exp.color} text-white text-sm font-semibold mb-4`}>
                      <FiBriefcase className="inline mr-2" />
                      {exp.company}
                    </div>

                    <h3 className="text-2xl font-bold text-gray-900 dark:text-white mb-2">
                      {exp.position}
                    </h3>

                    <div className="flex flex-wrap gap-4 text-sm text-gray-600 dark:text-gray-400 mb-4">
                      <span className="flex items-center">
                        <FiCalendar className="mr-2" />
                        {exp.period}
                      </span>
                      <span className="flex items-center">
                        <FiMapPin className="mr-2" />
                        {exp.location}
                      </span>
                    </div>

                    <p className="text-gray-700 dark:text-gray-300 mb-4 leading-relaxed">
                      {exp.description}
                    </p>

                    {/* Achievements */}
                    <ul className="space-y-2">
                      {exp.achievements.map((achievement, achIndex) => (
                        <li
                          key={achIndex}
                          className="flex items-start text-sm text-gray-600 dark:text-gray-400"
                        >
                          <span className="text-primary mr-2 mt-1">▸</span>
                          <span>{achievement}</span>
                        </li>
                      ))}
                    </ul>
                  </motion.div>
                </div>

                {/* Timeline Dot */}
                <div className="hidden md:flex absolute left-1/2 transform -translate-x-1/2 w-8 h-8 items-center justify-center">
                  <motion.div
                    initial={{ scale: 0 }}
                    animate={isInView ? { scale: 1 } : { scale: 0 }}
                    transition={{ delay: index * 0.3, duration: 0.5 }}
                    className={`w-6 h-6 rounded-full bg-gradient-to-r ${exp.color} shadow-lg`}
                  >
                    <div className="w-full h-full rounded-full bg-white dark:bg-gray-900 m-1"></div>
                  </motion.div>
                </div>

                {/* Spacer for alternating layout */}
                <div className="hidden md:block w-5/12"></div>
              </motion.div>
            ))}
          </div>
        </div>

        {/* Download CV Button */}
        <motion.div
          variants={itemVariants}
          className="text-center mt-16"
        >
          <motion.a
            href="/cv-luis-rios.pdf"
            download
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            className="inline-flex items-center space-x-2 px-8 py-4 bg-gradient-to-r from-blue-500 to-purple-600 text-white rounded-full font-semibold shadow-lg hover:shadow-xl transition-all duration-300 glow-effect"
          >
            <FiBriefcase size={20} />
            <span>Descargar Hoja de Vida Completa</span>
          </motion.a>
        </motion.div>
      </motion.div>
    </section>
  );
};

export default Experience;
