import React from 'react';
import { motion } from 'framer-motion';
import { FiGithub, FiLinkedin, FiMail, FiHeart, FiArrowUp } from 'react-icons/fi';

const Footer = () => {
  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const socialLinks = [
    {
      icon: <FiGithub size={24} />,
      url: 'https://github.com/luigi11munar',
      label: 'GitHub',
    },
    {
      icon: <FiLinkedin size={24} />,
      url: 'https://linkedin.com/in/luis-rios',
      label: 'LinkedIn',
    },
    {
      icon: <FiMail size={24} />,
      url: 'mailto:luigijhoan@gmail.com',
      label: 'Email',
    },
  ];

  const quickLinks = [
    { name: 'Inicio', href: '#hero' },
    { name: 'Sobre mí', href: '#about' },
    { name: 'Habilidades', href: '#skills' },
    { name: 'Proyectos', href: '#projects' },
    { name: 'Experiencia', href: '#experience' },
    { name: 'Contacto', href: '#contact' },
  ];

  return (
    <footer className="relative bg-gradient-to-br from-gray-900 via-blue-900 to-purple-900 text-white pt-16 pb-8">
      {/* Decorative top border */}
      <div className="absolute top-0 left-0 right-0 h-1 bg-gradient-to-r from-blue-500 via-purple-500 to-cyan-500"></div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Main Footer Content */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-12 mb-12">
          {/* Brand Section */}
          <div className="space-y-4">
            <motion.h3
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              className="text-3xl font-bold font-mono gradient-text"
            >
              Luis.dev
            </motion.h3>
            <p className="text-gray-300 leading-relaxed">
              Ingeniero de Sistemas especializado en desarrollo full stack, análisis de datos e inteligencia artificial.
            </p>
            <p className="text-gray-400 text-sm">
              Transformando ideas en soluciones tecnológicas innovadoras.
            </p>
          </div>

          {/* Quick Links */}
          <div>
            <h4 className="text-xl font-bold mb-6">Enlaces Rápidos</h4>
            <ul className="space-y-3">
              {quickLinks.map((link, index) => (
                <motion.li
                  key={index}
                  initial={{ opacity: 0, x: -20 }}
                  whileInView={{ opacity: 1, x: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: index * 0.1 }}
                >
                  <a
                    href={link.href}
                    className="text-gray-300 hover:text-primary transition-colors duration-200 flex items-center group"
                  >
                    <span className="mr-2 text-primary opacity-0 group-hover:opacity-100 transition-opacity">▸</span>
                    {link.name}
                  </a>
                </motion.li>
              ))}
            </ul>
          </div>

          {/* Contact & Social */}
          <div>
            <h4 className="text-xl font-bold mb-6">Conecta Conmigo</h4>
            <div className="space-y-4">
              <p className="text-gray-300">
                <span className="font-semibold">Email:</span><br />
                <a href="mailto:luigijhoan@gmail.com" className="hover:text-primary transition-colors">
                  luigijhoan@gmail.com
                </a>
              </p>
              <p className="text-gray-300">
                <span className="font-semibold">Teléfono:</span><br />
                <a href="tel:+573177259443" className="hover:text-primary transition-colors">
                  +57 317 725 9443
                </a>
              </p>

              {/* Social Icons */}
              <div className="flex space-x-4 pt-4">
                {socialLinks.map((social, index) => (
                  <motion.a
                    key={index}
                    href={social.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    whileHover={{ scale: 1.2, rotate: 5 }}
                    whileTap={{ scale: 0.9 }}
                    className="w-12 h-12 bg-white/10 backdrop-blur-sm rounded-lg flex items-center justify-center hover:bg-primary transition-all duration-300 shadow-lg hover:shadow-primary/50"
                    aria-label={social.label}
                  >
                    {social.icon}
                  </motion.a>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Divider */}
        <div className="border-t border-gray-700 my-8"></div>

        {/* Bottom Footer */}
        <div className="flex flex-col md:flex-row justify-between items-center space-y-4 md:space-y-0">
          <motion.p
            initial={{ opacity: 0 }}
            whileInView={{ opacity: 1 }}
            viewport={{ once: true }}
            className="text-gray-400 text-sm flex items-center"
          >
            © {new Date().getFullYear()} Luis Joaquín Ríos Munar. Hecho con{' '}
            <FiHeart className="mx-1 text-red-500 animate-pulse" /> y React
          </motion.p>

          <motion.p
            initial={{ opacity: 0 }}
            whileInView={{ opacity: 1 }}
            viewport={{ once: true }}
            className="text-gray-400 text-sm"
          >
            Diseñado y desarrollado con pasión 🚀
          </motion.p>
        </div>

        {/* Scroll to Top Button */}
        <motion.button
          onClick={scrollToTop}
          whileHover={{ scale: 1.1, y: -5 }}
          whileTap={{ scale: 0.9 }}
          className="fixed bottom-8 right-8 w-12 h-12 bg-gradient-to-r from-blue-500 to-purple-600 rounded-full flex items-center justify-center shadow-lg hover:shadow-xl transition-all duration-300 glow-effect z-50"
          aria-label="Scroll to top"
        >
          <FiArrowUp size={24} />
        </motion.button>
      </div>

      {/* Background Decoration */}
      <div className="absolute bottom-0 left-0 right-0 h-32 bg-gradient-to-t from-black/20 to-transparent pointer-events-none"></div>
    </footer>
  );
};

export default Footer;
